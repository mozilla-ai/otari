import type {
  RemoteEvent,
  RemoteSessionMode,
  RemoteSessionState,
  ReviewedFile,
} from "@/client"

export type ApprovalOutcome = "approved" | "denied" | "expired"

/** One thing the transcript shows, in the order the session's events put it. */
export type TranscriptEntry =
  | { kind: "prompt"; key: string; text: string }
  | { kind: "reply"; key: string; text: string; isStreaming: boolean }
  | {
      kind: "tool"
      key: string
      tool: string
      summary: string | null
      status: "running" | "done" | "failed"
    }
  | {
      kind: "approval"
      key: string
      approvalId: string
      tool: string
      summary: string
      /** Undefined while the call waits for a decision. */
      outcome?: ApprovalOutcome
    }
  | {
      kind: "review"
      key: string
      commandId: string
      branch: string | null
      head: string | null
      files: readonly ReviewedFile[]
      moreFiles: number
      diff: string
      isDiffTruncated: boolean
    }
  | { kind: "note"; key: string; text: string; isFailure: boolean }

/**
 * Folds a session's events, oldest first, into its transcript.
 *
 * Deltas build a reply until the agent's whole message replaces them; a turn
 * that ends before the whole message keeps what streamed. A tool call that
 * waits for a decision stays open until the runner says how it ended, or
 * until its turn ends, which leaves it expired.
 */
export function transcriptOf(
  events: readonly RemoteEvent[],
): TranscriptEntry[] {
  const entries: TranscriptEntry[] = []
  const byKey = new Map<string, TranscriptEntry>()
  const add = (entry: TranscriptEntry) => {
    byKey.set(entry.key, entry)
    entries.push(entry)
  }
  const note = (event: RemoteEvent, text: string, isFailure = false) =>
    add({ kind: "note", key: `note-${event.sequence}`, text, isFailure })
  const settle = () => {
    for (const entry of entries) {
      if (entry.kind === "reply") entry.isStreaming = false
      if (entry.kind === "approval" && !entry.outcome) entry.outcome = "expired"
    }
  }

  for (const event of events) {
    switch (event.type) {
      case "turn.started":
        add({
          kind: "prompt",
          key: `prompt-${event.turn_id}`,
          text: event.payload.text,
        })
        break
      case "agent.message.delta":
      case "agent.message": {
        const key = `reply-${event.payload.message_id}`
        const isWhole = event.type === "agent.message"
        const reply = byKey.get(key)
        if (reply?.kind === "reply") {
          reply.text = isWhole
            ? event.payload.text
            : reply.text + event.payload.text
          reply.isStreaming = !isWhole
        } else {
          add({
            kind: "reply",
            key,
            text: event.payload.text,
            isStreaming: !isWhole,
          })
        }
        break
      }
      case "tool.started":
        add({
          kind: "tool",
          key: `tool-${event.payload.call_id}`,
          tool: event.payload.tool,
          summary: event.payload.summary ?? null,
          status: "running",
        })
        break
      case "tool.completed": {
        const tool = byKey.get(`tool-${event.payload.call_id}`)
        if (tool?.kind === "tool") {
          tool.status = event.payload.is_error ? "failed" : "done"
        }
        break
      }
      case "approval.requested":
        add({
          kind: "approval",
          key: `approval-${event.payload.approval_id}`,
          approvalId: event.payload.approval_id,
          tool: event.payload.tool,
          summary: event.payload.summary,
        })
        break
      case "approval.resolved": {
        const approval = byKey.get(`approval-${event.payload.approval_id}`)
        if (approval?.kind === "approval") {
          approval.outcome = event.payload.outcome
        }
        break
      }
      case "session.mode_changed":
        note(event, `Switched to ${event.payload.mode} mode`)
        break
      case "turn.completed":
        settle()
        break
      case "turn.interrupted":
        settle()
        note(event, "Interrupted")
        break
      case "turn.failed":
        settle()
        note(event, `The turn failed: ${event.payload.error}`, true)
        break
      case "session.runner_lost":
        note(event, "The runner stopped reporting")
        break
      case "session.failed":
        settle()
        note(event, `The session failed: ${event.payload.error}`, true)
        break
      case "session.closed":
        settle()
        note(event, "Session closed")
        break
      case "workspace.reviewed": {
        const review = event.payload
        if (review.error) {
          note(event, `The review failed: ${review.error}`, true)
          break
        }
        add({
          kind: "review",
          key: `review-${event.sequence}`,
          commandId: review.command_id,
          branch: review.branch ?? null,
          head: review.head ?? null,
          files: review.files ?? [],
          moreFiles: review.more_files ?? 0,
          diff: review.diff ?? "",
          isDiffTruncated: review.diff_truncated ?? false,
        })
        break
      }
      default:
        break
    }
  }
  return entries
}

/**
 * The command id of the turn still running at the end of `events`, or
 * undefined when none is.
 */
export function runningTurnOf(
  events: readonly RemoteEvent[],
): string | undefined {
  let running: string | undefined
  for (const event of events) {
    if (event.type === "turn.started") running = event.payload.command_id
    else if (TURN_ENDS.has(event.type)) running = undefined
  }
  return running
}

const TURN_ENDS = new Set<RemoteEvent["type"]>([
  "turn.completed",
  "turn.interrupted",
  "turn.failed",
  "session.failed",
  "session.closed",
])

// Control characters and bidirectional overrides can make a file name or a
// line of code read as something else, so a review shows each as a mark.
const HIDDEN =
  // biome-ignore lint/suspicious/noControlCharactersInRegex: matching them is what this pattern is for
  /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g

/** `text` with every character that could disguise it replaced by U+FFFD. */
export function visible(text: string): string {
  return text.replace(HIDDEN, "\ufffd")
}

/** Whether `events` hold the answer to the review sent as `commandId`. */
export function isReviewAnswered(
  events: readonly RemoteEvent[],
  commandId: string,
): boolean {
  return events.some(
    (event) =>
      event.type === "workspace.reviewed" &&
      event.payload.command_id === commandId,
  )
}

export const STATE_LABELS: Record<RemoteSessionState, string> = {
  created: "Starting",
  ready: "Ready",
  running: "Working",
  waiting_approval: "Waiting for approval",
  unknown: "Runner lost",
  failed: "Failed",
  closed: "Closed",
}

export const STATE_DOTS: Record<RemoteSessionState, string> = {
  created: "bg-text-subtle",
  ready: "bg-success",
  running: "bg-accent",
  waiting_approval: "bg-warning",
  unknown: "bg-warning",
  failed: "bg-danger",
  closed: "bg-text-subtle",
}

export const MODE_LABELS: Record<RemoteSessionMode, string> = {
  approval: "Approval",
  plan: "Plan",
  auto: "Auto",
}

export const MODE_DESCRIPTIONS: Record<RemoteSessionMode, string> = {
  approval: "Tool calls that change something wait for your approval.",
  plan: "Tool calls that change something are refused.",
  auto: "Tool calls run without asking.",
}
