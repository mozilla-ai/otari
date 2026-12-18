import { ApiError, type RemoteApi } from "./api"
import type { RemoteEvent, Session } from "./types"

const FIRST_RETRY_MS = 1_000
const LAST_RETRY_MS = 30_000
const REFUSALS = new Set([401, 403, 404])
const REFRESH_MS = 250

export interface FeedListener {
  /** The session or its events changed. */
  changed(): void
  /** Following stopped for good: signed out, or not the caller's session. */
  refused(error: ApiError): void
}

/**
 * A session's snapshot and events, kept current from the event stream. Each
 * event that can move the session's state reads the snapshot again, since the
 * gateway owns the session's lifecycle.
 */
export class SessionFeed {
  session: Session | undefined
  readonly events: RemoteEvent[] = []
  private readonly controller = new AbortController()
  private refreshTimer: ReturnType<typeof setTimeout> | undefined

  constructor(
    private readonly api: RemoteApi,
    readonly sessionId: string,
    private readonly listener: FeedListener,
    private readonly sleep: (ms: number, signal: AbortSignal) => Promise<void> = pause,
  ) {}

  get lastSequence(): number {
    return this.events.at(-1)?.sequence ?? 0
  }

  /** Follows the session until it closes, its stream is refused, or `dispose`. */
  async run(): Promise<void> {
    const { signal } = this.controller
    let retryMs = FIRST_RETRY_MS
    let isClosed = false
    const onEvent = (event: RemoteEvent) => {
      retryMs = FIRST_RETRY_MS
      if (event.sequence <= this.lastSequence) return
      this.events.push(event)
      if (!event.type.startsWith("agent.")) this.refreshSoon()
      if (event.type === "session.closed") isClosed = true
      this.listener.changed()
    }
    while (!signal.aborted && !isClosed) {
      try {
        if (!this.session) await this.refresh()
        await this.api.follow(this.sessionId, this.lastSequence, onEvent, signal)
      } catch (error) {
        if (signal.aborted) return
        if (error instanceof ApiError && REFUSALS.has(error.status)) {
          this.listener.refused(error)
          return
        }
        await this.sleep(retryMs, signal)
        retryMs = Math.min(retryMs * 2, LAST_RETRY_MS)
      }
    }
  }

  dispose(): void {
    clearTimeout(this.refreshTimer)
    this.controller.abort()
  }

  private async refresh(): Promise<void> {
    this.session = await this.api.session(this.sessionId)
    this.listener.changed()
  }

  private refreshSoon(): void {
    clearTimeout(this.refreshTimer)
    this.refreshTimer = setTimeout(() => {
      this.refresh().catch(() => undefined)
    }, REFRESH_MS)
  }
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms)
    signal.addEventListener("abort", () => {
      clearTimeout(timer)
      resolve()
    })
  })
}
