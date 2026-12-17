import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"

import type {
  CreateRemoteSessionRequest,
  RemoteCommand,
  RemoteCommandReceipt,
  RemoteEvent,
  RemoteEventPage,
  RemoteRunner,
  RemoteSession,
} from "@/client"
import { apiFetch, apiStream, retryUnlessNotFound } from "@/shared/api/client"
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

/** Starts a session on one of the caller's runners. */
export function useCreateRemoteSession() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (request: CreateRemoteSessionRequest) =>
      apiFetch<RemoteSession>("/remote/sessions", {
        method: "POST",
        body: JSON.stringify(request),
      }),
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: [REMOTE, "sessions"] }),
  })
}

export function useRemoteSession(sessionId: string) {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: remoteSessionKey(sessionId),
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

export function remoteEventsKey(sessionId: string) {
  return [REMOTE, "events", sessionId] as const
}

export function remoteSessionKey(sessionId: string) {
  return [REMOTE, "sessions", sessionId] as const
}

export function useRemoteEvents(sessionId: string) {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: remoteEventsKey(sessionId),
    queryFn: () => readRemoteEvents(sessionId),
    retry: retryUnlessNotFound(queryClient),
  })
}

/**
 * Follows a session's events after `after` as the gateway streams them,
 * calling `onEvent` with each in order. Resolves when the gateway ends the
 * stream: after a closed session's last event, or after a few minutes, when
 * the caller reconnects from the last event it got.
 */
export async function followRemoteEvents(
  sessionId: string,
  after: number,
  onEvent: (event: RemoteEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await apiStream(
    `/remote/sessions/${encodeURIComponent(sessionId)}/events/stream?after=${after}`,
    { signal },
  )
  const reader = (response.body as ReadableStream<Uint8Array>).getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) return
      buffer += decoder.decode(value, { stream: true })
      const frames = buffer.split("\n\n")
      buffer = frames.pop() ?? ""
      for (const frame of frames) {
        // A frame without data is the gateway's keepalive comment.
        const data = frame
          .split("\n")
          .find((line) => line.startsWith("data:"))
          ?.slice("data:".length)
        if (data) onEvent(JSON.parse(data) as RemoteEvent)
      }
    }
  } finally {
    reader.releaseLock()
  }
}

/** A new command id; also safe outside a secure context, where `randomUUID` is missing. */
export function newCommandId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  return `cmd_${Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("")}`
}

/** Queues a message, an interrupt or a close for the session's runner. */
export function useSendRemoteCommand(sessionId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (command: RemoteCommand) =>
      apiFetch<RemoteCommandReceipt>(
        `/remote/sessions/${encodeURIComponent(sessionId)}/commands`,
        { method: "POST", body: JSON.stringify(command) },
      ),
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: remoteSessionKey(sessionId) }),
  })
}
