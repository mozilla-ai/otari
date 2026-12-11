import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type { ActivationApiKey, WorkspaceActivation } from "@/client"
import { apiFetch } from "@/shared/api/client"
import {
  ACTIVATION,
  HOSTED_PROVIDERS,
  KEYS,
  MODELS,
  NO_RETRY,
  ORGANIZATION_PROVIDER_KEYS,
  PROVIDERS,
  USAGE,
  workspaceMeta,
} from "@/shared/api/queryKeys"

// ---------------------------------------------------------------------------
// The first-request setup guide
// ---------------------------------------------------------------------------

// How often the guide asks whether the workspace's first request has landed.
// Only while it is on screen and still waiting (the card passes `enabled`), and
// the answer is one or two indexed reads server-side, so this is the interval
// that makes "send the request, watch it arrive" feel live without polling for a
// dashboard nobody is looking at.
const ACTIVATION_POLL_MS = 4_000

/**
 * Where the selected workspace stands on its first successful request.
 *
 * Polls only while the guide is actually being offered, which is also the only
 * state whose answer can still change on its own. A workspace that activated
 * cannot go back, and one whose guide was dismissed (or turned off for the
 * deployment) has nothing to wait for, so both stop the interval rather than
 * asking every few seconds for the life of the page.
 */
export function useWorkspaceActivation(
  workspaceId: string | null,
  enabled = true,
  /** False for a reader beside the guide, so the guide's own poll is the only one. */
  { poll = true }: { poll?: boolean } = {},
) {
  return useQuery({
    queryKey: [ACTIVATION, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceActivation>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/activation`,
      ),
    enabled: enabled && workspaceId !== null,
    refetchInterval: (query) =>
      poll && query.state.data?.experience_eligible
        ? ACTIVATION_POLL_MS
        : false,
    // A failed check is reported on the card, which offers "Check now": retrying
    // twice behind the operator's back would only delay that by a poll interval.
    ...NO_RETRY,
  })
}

// Issues the workspace's setup key and returns its plaintext exactly once, like
// `useCreateKey`: the caller shows it and must never write the response into the
// query cache. KEYS is invalidated because the key it rotates is an ordinary row
// on the Keys page, and ACTIVATION because the guide's state now records it.
export function useCreateActivationKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (workspaceId: string) =>
      apiFetch<ActivationApiKey>(
        `/workspaces/${encodeURIComponent(workspaceId)}/activation/key`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
      void queryClient.invalidateQueries({ queryKey: [ACTIVATION] })
    },
  })
}

// Permanent, and idempotent server-side. Only ACTIVATION is invalidated:
// dismissing retires the card and leaves the key it issued alone, so nothing on
// the Keys page changed.
export function useDismissActivation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (workspaceId: string) =>
      apiFetch<{ message: string }>(
        `/workspaces/${encodeURIComponent(workspaceId)}/activation/dismiss`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ACTIVATION] })
    },
  })
}

// ---------------------------------------------------------------------------
// The full-page first run
// ---------------------------------------------------------------------------

// How often the full-page first run asks, while it waits for the request. The
// dashboard's own poll (`ACTIVATION_POLL_MS`) stops in the background, which is
// where the person is when they send it.
const LISTENING_POLL_MS = 4_000

/**
 * The workspace's activation, read on the same key as `useWorkspaceActivation`
 * so every reader shares one answer, and, while `isListening`, polled even with
 * the tab hidden.
 *
 * `useWorkspaceActivation` stops in the background, which is the moment the
 * person is in their terminal sending the request; with window focus refetches
 * off app-wide, they came back to a page that had not looked yet. This observer
 * keeps asking in the background and asks again on return, but only from the
 * fork on, where a request can land, so a first run left open on its welcome or
 * provider screens does not ask every four seconds for as long as it stays open.
 */
export function useWatchedActivation(
  workspaceId: string | undefined,
  enabled: boolean,
  isListening: boolean,
) {
  return useQuery({
    queryKey: [ACTIVATION, workspaceId ?? null],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceActivation>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/activation`,
      ),
    enabled: enabled && workspaceId !== undefined,
    refetchInterval: (query) =>
      isListening && query.state.data?.experience_eligible
        ? LISTENING_POLL_MS
        : false,
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: isListening,
    ...NO_RETRY,
  })
}

/**
 * Switches a setup key to accept any `user`. The guide's key is minted on the
 * deployment's `reject_user_mismatch` default, and Claude Code sends a `user`
 * of its own, which that default answers with 403. The guide's mint takes no
 * options, so the key is switched over on the member surface right after, where
 * the caller owns it. Spend still binds to the caller.
 */
function acceptAnyUser(keyId: string): Promise<unknown> {
  return apiFetch(`/organizations/me/keys/${encodeURIComponent(keyId)}`, {
    method: "PATCH",
    body: JSON.stringify({ reject_user_mismatch: false }),
  })
}

/** A setup key just minted, and whether the switch for coding tools failed. */
export type MintedSetupKey = ActivationApiKey & { switchFailed: boolean }

/**
 * Mints (or rotates) the workspace's setup key and lets it serve a coding
 * tool. Its plaintext is returned once, like `useCreateActivationKey`'s, and
 * never written into the query cache. A failed switch does not discard the key:
 * the secret was shown nowhere else, so it comes back with `switchFailed` and
 * the caller retries the switch alone (`useAcceptAnyUser`).
 */
export function useMintSetupKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (workspaceId: string): Promise<MintedSetupKey> => {
      const key = await apiFetch<ActivationApiKey>(
        `/workspaces/${encodeURIComponent(workspaceId)}/activation/key`,
        { method: "POST" },
      )
      try {
        await acceptAnyUser(key.key_id)
        return { ...key, switchFailed: false }
      } catch {
        return { ...key, switchFailed: true }
      }
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
      void queryClient.invalidateQueries({ queryKey: [ACTIVATION] })
    },
  })
}

/**
 * The same switch for a setup key an earlier visit issued, whose secret is
 * gone but which may still have been minted on the default.
 */
export function useAcceptAnyUser() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: acceptAnyUser,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
    },
  })
}

/**
 * Reads again, and waits for, everything the first-run offer decides on: the
 * activation, whether a request was served, the providers and the models.
 *
 * For a page that changed them while first run was out of sight (an import
 * that stored a provider key and sent a test call), so the offer weighs the
 * new answers rather than the ones it cached before the page opened. Inactive
 * queries are read too: nothing observes them until the offer mounts again.
 */
export function useRefreshFirstRequestReads(): () => Promise<void> {
  const queryClient = useQueryClient()
  return async () => {
    await Promise.all(
      [
        [ACTIVATION],
        [USAGE, "first-request"],
        [PROVIDERS],
        [HOSTED_PROVIDERS],
        [ORGANIZATION_PROVIDER_KEYS],
        [MODELS],
      ].map((queryKey) =>
        queryClient.invalidateQueries({ queryKey, refetchType: "all" }),
      ),
    )
  }
}
