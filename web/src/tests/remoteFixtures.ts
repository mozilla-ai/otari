import type { RemoteEvent, RemoteRunner, RemoteSession } from "@/client"

export const SESSION_ID = "rs_0123456789abcdef0123456789abcdef"

export function remoteSession(
  overrides: Partial<RemoteSession> = {},
): RemoteSession {
  return {
    id: SESSION_ID,
    runner_id: "rr_laptop",
    project_id: "otari",
    agent: "pi",
    model: null,
    state: "ready",
    mode: "approval",
    runner_reachability: "online",
    last_sequence: 0,
    created_at: "2026-12-17T09:00:00Z",
    updated_at: "2026-12-17T09:05:00Z",
    ...overrides,
  }
}

export function remoteRunner(
  overrides: Partial<RemoteRunner> = {},
): RemoteRunner {
  return {
    id: "rr_laptop",
    label: "laptop",
    projects: ["otari", "docs"],
    agents: [
      {
        agent: "pi",
        label: "Pi on Otari",
        capabilities: {
          interrupt: true,
          approvals: true,
          resume: false,
          steer: false,
        },
      },
    ],
    reachability: "online",
    last_seen_at: "2026-12-17T09:05:00Z",
    ...overrides,
  }
}

type Spec = { type: RemoteEvent["type"]; turn?: string; payload?: object }

/** A session's events, numbered from `first`, as the gateway would send them. */
export function remoteEvents(specs: readonly Spec[], first = 1): RemoteEvent[] {
  return specs.map(
    (spec, index) =>
      ({
        schema_version: 1,
        event_id: `evt_${first + index}`,
        session_id: SESSION_ID,
        sequence: first + index,
        occurred_at: "2026-12-17T09:00:00Z",
        turn_id: spec.turn ?? null,
        type: spec.type,
        payload: spec.payload ?? {},
      }) as RemoteEvent,
  )
}

/** One turn: the prompt, a reply streamed in two parts, then the whole reply. */
export function answeredTurn(turn: string, prompt: string, reply: string) {
  const message = `msg_${turn}`
  const half = Math.ceil(reply.length / 2)
  return [
    {
      type: "turn.started",
      turn,
      payload: { command_id: `cmd_${turn}`, text: prompt },
    },
    {
      type: "agent.message.delta",
      turn,
      payload: { message_id: message, text: reply.slice(0, half) },
    },
    {
      type: "agent.message.delta",
      turn,
      payload: { message_id: message, text: reply.slice(half) },
    },
    {
      type: "agent.message",
      turn,
      payload: { message_id: message, text: reply },
    },
    { type: "turn.completed", turn },
  ] as const satisfies readonly Spec[]
}
