import { useQuery, useQueryClient } from "@tanstack/react-query"

import type {
  RemoteEvent,
  RemoteEventPage,
  RemoteRunner,
  RemoteSession,
} from "@/client"
import { apiFetch, retryUnlessNotFound } from "@/shared/api/client"
import { REMOTE } from "@/shared/api/queryKeys"

// Otari Remote (`/remote`): the caller's runners and the agent sessions on
// them. Every read is the caller's own; someone else's session answers 404.

/** The caller's sessions, most recently active first. */
export function useRemoteSessions() {
  return useQuery({
    queryKey: [REMOTE, "sessions"],
    queryFn: () => apiFetch<RemoteSession[]>("/remote/sessions"),
    staleTime: 10_000,
  })
}

/** The caller's runners, with whether each is reporting. */
export function useRemoteRunners() {
  return useQuery({
    queryKey: [REMOTE, "runners"],
    queryFn: () => apiFetch<RemoteRunner[]>("/remote/runners"),
    staleTime: 10_000,
  })
}

export function useRemoteSession(sessionId: string) {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: [REMOTE, "sessions", sessionId],
    queryFn: () =>
      apiFetch<RemoteSession>(
        `/remote/sessions/${encodeURIComponent(sessionId)}`,
      ),
    retry: retryUnlessNotFound(queryClient),
  })
}

/**
 * Every event of a session after `after`, in order, read a page at a time up
 * to the session's latest sequence as the first page reported it.
 */
export async function readRemoteEvents(
  sessionId: string,
  after = 0,
): Promise<RemoteEvent[]> {
  const path = `/remote/sessions/${encodeURIComponent(sessionId)}/events`
  const events: RemoteEvent[] = []
  let cursor = after
  let last: number | undefined
  while (last === undefined || cursor < last) {
    const page = await apiFetch<RemoteEventPage>(`${path}?after=${cursor}`)
    last ??= page.last_sequence
    const final = page.events.at(-1)
    if (final === undefined) break
    events.push(...page.events)
    cursor = final.sequence
  }
  return events
}

export function useRemoteEvents(sessionId: string) {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: [REMOTE, "events", sessionId],
    queryFn: () => readRemoteEvents(sessionId),
    retry: retryUnlessNotFound(queryClient),
  })
}
