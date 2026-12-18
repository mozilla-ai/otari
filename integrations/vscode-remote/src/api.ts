import { SseParser } from "./sse"
import type { Command, CommandReceipt, CreateSessionRequest, EventPage, RemoteEvent, Runner, Session } from "./types"

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message)
  }
}

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"])

/** Whether a key sent to `url` stays off the network or travels encrypted. */
export function encryptedOrLocal(url: string): boolean {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return false
  }
  return parsed.protocol === "https:" || (parsed.protocol === "http:" && LOCAL_HOSTS.has(parsed.hostname))
}

/** Why `url` cannot be a gateway's base URL, or undefined when it can. */
export function gatewayUrlProblem(url: string): string | undefined {
  try {
    const parsed = new URL(url.trim())
    if ((parsed.protocol === "http:" || parsed.protocol === "https:") && !parsed.username && !parsed.password) {
      return undefined
    }
  } catch {
    // Reported below.
  }
  return "Enter the gateway's http or https URL, such as https://otari.example.com."
}

/** The Remote API at `baseUrl`, called with a key that has the remote:control scope. */
export class RemoteApi {
  private readonly root: string

  constructor(
    baseUrl: string,
    private readonly key: string,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {
    this.root = `${baseUrl.replace(/\/+$/, "")}/api/v1/remote`
  }

  runners(): Promise<Runner[]> {
    return this.call("GET", "/runners")
  }

  sessions(): Promise<Session[]> {
    return this.call("GET", "/sessions")
  }

  session(sessionId: string): Promise<Session> {
    return this.call("GET", `/sessions/${encodeURIComponent(sessionId)}`)
  }

  createSession(request: CreateSessionRequest): Promise<Session> {
    return this.call("POST", "/sessions", request)
  }

  send(sessionId: string, command: Command): Promise<CommandReceipt> {
    return this.call("POST", `/sessions/${encodeURIComponent(sessionId)}/commands`, {
      ...command,
      command_id: newCommandId(),
    })
  }

  /** Every event after `after`, read a page at a time up to the latest sequence the first page reported. */
  async events(sessionId: string, after = 0): Promise<RemoteEvent[]> {
    const events: RemoteEvent[] = []
    let cursor = after
    let last: number | undefined
    while (last === undefined || cursor < last) {
      const page = await this.call<EventPage>(
        "GET",
        `/sessions/${encodeURIComponent(sessionId)}/events?after=${cursor}`,
      )
      last ??= page.last_sequence
      const final = page.events.at(-1)
      if (final === undefined) break
      events.push(...page.events)
      cursor = final.sequence
    }
    return events
  }

  /**
   * Calls `onEvent` with each event after `after` as the gateway streams it, and
   * returns when the stream ends. The gateway ends it after a closed session's
   * last event, or after a few minutes: call again to keep following.
   */
  async follow(
    sessionId: string,
    after: number,
    onEvent: (event: RemoteEvent) => void,
    signal: AbortSignal,
  ): Promise<void> {
    const response = await this.fetchImpl(
      `${this.root}/sessions/${encodeURIComponent(sessionId)}/events/stream?after=${after}`,
      { headers: { ...this.headers(), Accept: "text/event-stream" }, signal },
    )
    if (!response.ok) throw await errorOf(response)
    if (!response.body) return
    const parser = new SseParser()
    const decoder = new TextDecoder()
    const reader = response.body.getReader()
    for (;;) {
      const { done, value } = await reader.read()
      if (done) return
      for (const message of parser.push(decoder.decode(value, { stream: true }))) {
        onEvent(JSON.parse(message.data) as RemoteEvent)
      }
    }
  }

  private headers(): Record<string, string> {
    return { Authorization: `Bearer ${this.key}` }
  }

  private async call<T>(method: string, path: string, body?: unknown): Promise<T> {
    const response = await this.fetchImpl(`${this.root}${path}`, {
      method,
      headers: {
        ...this.headers(),
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
    if (!response.ok) throw await errorOf(response)
    return (await response.json()) as T
  }
}

async function errorOf(response: Response): Promise<ApiError> {
  let detail: unknown
  try {
    detail = ((await response.json()) as { detail?: unknown }).detail
  } catch {
    detail = undefined
  }
  const message =
    typeof detail === "string"
      ? detail
      : response.status === 401
        ? "The gateway refused the key."
        : response.status === 403
          ? "The key does not have the remote:control scope."
          : `The gateway answered ${response.status}.`
  return new ApiError(response.status, message)
}

function newCommandId(): string {
  return crypto.randomUUID().replace(/-/g, "")
}
