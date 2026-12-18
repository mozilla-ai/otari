// The Remote API's shapes, as docs/public/openapi.json describes them under
// /api/v1/remote. Only the fields this extension reads are spelled out.

export type SessionState = "created" | "ready" | "running" | "waiting_approval" | "unknown" | "failed" | "closed"

export type SessionMode = "approval" | "plan" | "auto"

export type Reachability = "online" | "stale" | "offline"

export interface AgentDescriptor {
  agent: string
  label: string
  capabilities: {
    interrupt: boolean
    steer: boolean
    resume: boolean
    approvals: boolean
  }
}

export interface Runner {
  id: string
  label: string
  reachability: Reachability
  last_seen_at: string | null
  agents: AgentDescriptor[]
  projects: string[]
}

export interface Session {
  id: string
  runner_id: string
  runner_reachability: Reachability
  project_id: string
  agent: string
  model: string | null
  state: SessionState
  mode: SessionMode
  last_sequence: number
  created_at: string
  updated_at: string
}

export interface CreateSessionRequest {
  runner_id: string
  project_id: string
  agent: string
  model?: string
  mode?: SessionMode
}

export type ApprovalOutcome = "approved" | "denied" | "expired"

export interface ReviewedFile {
  path: string
  status: "modified" | "added" | "deleted" | "renamed" | "copied" | "type_changed" | "conflicted" | "untracked"
  previous_path?: string | null
  insertions?: number | null
  deletions?: number | null
}

interface EventBase {
  event_id: string
  session_id: string
  sequence: number
  occurred_at: string
  turn_id?: string | null
}

type Event<T extends string, P> = EventBase & { type: T; payload: P }

export type RemoteEvent =
  | Event<
      "session.created",
      {
        runner_id: string
        project_id: string
        agent: string
        model?: string | null
        mode: SessionMode
      }
    >
  | Event<"session.ready", { native_session_id?: string | null }>
  | Event<"session.mode_changed", { mode: SessionMode }>
  | Event<"session.runner_lost", Record<string, never>>
  | Event<"session.failed", { error: string }>
  | Event<"session.closed", Record<string, never>>
  | Event<"turn.started", { command_id: string; text: string }>
  | Event<"turn.completed", Record<string, never>>
  | Event<"turn.interrupted", Record<string, never>>
  | Event<"turn.failed", { error: string }>
  | Event<"agent.message.delta", { message_id: string; text: string }>
  | Event<"agent.message", { message_id: string; text: string }>
  | Event<"tool.started", { call_id: string; tool: string; summary?: string | null }>
  | Event<"tool.completed", { call_id: string; is_error: boolean }>
  | Event<"approval.requested", { approval_id: string; tool: string; summary: string; expires_at: string }>
  | Event<"approval.resolved", { approval_id: string; outcome: ApprovalOutcome }>
  | Event<
      "workspace.reviewed",
      {
        command_id: string
        error?: string | null
        branch?: string | null
        head?: string | null
        files?: ReviewedFile[]
        more_files?: number
        diff?: string
        diff_truncated?: boolean
      }
    >

export interface EventPage {
  events: RemoteEvent[]
  last_sequence: number
}

export type Command =
  | { kind: "message"; text: string }
  | { kind: "interrupt" }
  | { kind: "close" }
  | { kind: "approve"; approval_id: string }
  | { kind: "deny"; approval_id: string }
  | { kind: "set_mode"; mode: SessionMode }
  | { kind: "review" }

export interface CommandReceipt {
  command_id: string
  kind: string
  status: "queued" | "claimed" | "done" | "failed"
  error: string | null
  created_at: string
}
