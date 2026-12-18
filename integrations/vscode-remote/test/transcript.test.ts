import { describe, expect, it } from "vitest"

import { runningTurnOf, transcriptOf, visible } from "../src/transcript"
import type { RemoteEvent } from "../src/types"

let sequence = 0
function event<T extends RemoteEvent["type"]>(
  type: T,
  payload: Extract<RemoteEvent, { type: T }>["payload"],
  turnId: string | null = "t1",
): RemoteEvent {
  sequence += 1
  return {
    event_id: `e${sequence}`,
    session_id: "s1",
    sequence,
    occurred_at: "2026-12-18T10:00:00Z",
    turn_id: turnId,
    type,
    payload,
  } as RemoteEvent
}

describe("transcriptOf", () => {
  it("builds a reply from deltas and replaces it with the whole message", () => {
    const events = [
      event("turn.started", { command_id: "cmd00001", text: "Fix the bug" }),
      event("agent.message.delta", { message_id: "m1", text: "Look" }),
      event("agent.message.delta", { message_id: "m1", text: "ing" }),
    ]
    expect(transcriptOf(events).at(-1)).toMatchObject({ kind: "reply", text: "Looking", isStreaming: true })

    events.push(event("agent.message", { message_id: "m1", text: "Fixed it." }))
    expect(transcriptOf(events).map((entry) => entry.kind)).toEqual(["prompt", "reply"])
    expect(transcriptOf(events).at(-1)).toMatchObject({ text: "Fixed it.", isStreaming: false })
  })

  it("leaves an approval waiting until it is resolved, and expires it when the turn ends", () => {
    const requested = [
      event("turn.started", { command_id: "cmd00002", text: "Run the tests" }),
      event("approval.requested", {
        approval_id: "a1",
        tool: "bash",
        summary: "pytest",
        expires_at: "2026-12-18T10:05:00Z",
      }),
    ]
    const waiting = transcriptOf(requested).at(-1)
    expect(waiting).toMatchObject({ kind: "approval", approvalId: "a1" })
    expect(waiting?.kind === "approval" && waiting.outcome).toBeUndefined()
    expect(runningTurnOf(requested)).toBe("cmd00002")

    const approved = [...requested, event("approval.resolved", { approval_id: "a1", outcome: "approved" })]
    expect(transcriptOf(approved).at(-1)).toMatchObject({ outcome: "approved" })

    const ended = [...requested, event("turn.interrupted", {})]
    expect(transcriptOf(ended).find((entry) => entry.kind === "approval")).toMatchObject({ outcome: "expired" })
    expect(runningTurnOf(ended)).toBeUndefined()
  })

  it("marks a tool call done or failed", () => {
    const entries = transcriptOf([
      event("tool.started", { call_id: "c1", tool: "read", summary: "README.md" }),
      event("tool.started", { call_id: "c2", tool: "bash", summary: "make" }),
      event("tool.completed", { call_id: "c1", is_error: false }),
      event("tool.completed", { call_id: "c2", is_error: true }),
    ])
    expect(entries.map((entry) => entry.kind === "tool" && entry.status)).toEqual(["done", "failed"])
  })

  it("shows a review, or a note when the runner could not read the changes", () => {
    const entries = transcriptOf([
      event(
        "workspace.reviewed",
        {
          command_id: "rev00001",
          branch: "main",
          head: "abc123",
          files: [{ path: "app.py", status: "modified", insertions: 2, deletions: 1 }],
          diff: "--- a/app.py\n+++ b/app.py\n",
        },
        null,
      ),
      event("workspace.reviewed", { command_id: "rev00002", error: "not_a_repository" }, null),
    ])
    expect(entries[0]).toMatchObject({ kind: "review", branch: "main", files: [{ path: "app.py" }] })
    expect(entries[1]).toMatchObject({ kind: "note", isFailure: true, text: "The review failed: not_a_repository" })
  })
})

describe("visible", () => {
  it("marks bidirectional overrides and control characters, keeping tabs and line breaks", () => {
    expect(visible("a‮b\u0007c\td\r\ne")).toBe("a�b�c\td\ne")
  })
})
