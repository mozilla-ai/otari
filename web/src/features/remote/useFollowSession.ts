import { useQueryClient } from "@tanstack/react-query"
import { useEffect } from "react"

import type { RemoteEvent } from "@/client"
import { ApiError } from "@/shared/api/client"
import {
  followRemoteEvents,
  remoteEventsKey,
  remoteSessionKey,
} from "@/shared/api/remote"

const FIRST_RETRY_MS = 1_000
const LAST_RETRY_MS = 30_000
const REFUSALS = new Set([401, 403, 404])

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms)
    signal.addEventListener("abort", () => {
      clearTimeout(timer)
      resolve()
    })
  })
}

/**
 * Keeps a session's cached events up to date while `isFollowing`, from the
 * last event already read, reconnecting whenever the stream ends or drops,
 * until the session closes or the page goes. Each event that can move the
 * session's state refreshes the session too.
 */
export function useFollowSession(sessionId: string, isFollowing: boolean) {
  const queryClient = useQueryClient()

  useEffect(() => {
    if (!isFollowing) return
    const controller = new AbortController()
    const { signal } = controller
    const key = remoteEventsKey(sessionId)
    const lastSequence = () =>
      queryClient.getQueryData<RemoteEvent[]>(key)?.at(-1)?.sequence ?? 0

    const follow = async () => {
      let retryMs = FIRST_RETRY_MS
      let isClosed = false
      const onEvent = (event: RemoteEvent) => {
        retryMs = FIRST_RETRY_MS
        queryClient.setQueryData<RemoteEvent[]>(key, (events = []) =>
          event.sequence > (events.at(-1)?.sequence ?? 0)
            ? [...events, event]
            : events,
        )
        if (!event.type.startsWith("agent.")) {
          void queryClient.invalidateQueries({
            queryKey: remoteSessionKey(sessionId),
          })
        }
        if (event.type === "session.closed") isClosed = true
      }
      while (!signal.aborted && !isClosed) {
        try {
          await followRemoteEvents(sessionId, lastSequence(), onEvent, signal)
        } catch (error) {
          if (signal.aborted) return
          // Signed out, or not this caller's session: retrying changes nothing.
          if (error instanceof ApiError && REFUSALS.has(error.status)) return
          await pause(retryMs, signal)
          retryMs = Math.min(retryMs * 2, LAST_RETRY_MS)
        }
      }
    }

    void follow()
    return () => controller.abort()
  }, [sessionId, isFollowing, queryClient])
}
