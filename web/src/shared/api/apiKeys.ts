import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type {
  ApiKey,
  CreateFederationRuleRequest,
  CreateKeyRequest,
  CreateKeyResponse,
  CreateOwnKeyRequest,
  EndUser,
  EndUserCount,
  FederationRule,
  UpdateKeyRequest,
  UpdateOwnKeyRequest,
} from "@/client"
import { apiFetch } from "@/shared/api/client"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { fetchAllRows } from "@/shared/api/paging"
import {
  FEDERATION_RULES,
  KEY_END_USERS,
  KEYS,
  workspaceMeta,
} from "@/shared/api/queryKeys"

// Which of the two key surfaces this caller may act on.
//
// `/keys` is deployment-wide and refuses anyone who does not operate the
// deployment; `/organizations/me/keys` serves the caller's own keys, in
// workspaces they belong to (otari-ai#1941). Both answer identical shapes, so
// the key hooks below differ only in the prefix they ask. Same construction as
// `useUsageScope` above, for the same reasons: the organization context is what
// the shell already reads, an errored context takes the wider surface, and the
// base is part of every query key it feeds.
export function useKeysScope(): {
  base: string
  isReady: boolean
  isDeploymentWide: boolean
} {
  const { isOperator: isDeploymentWide, isSettled } = useDeploymentOperator()
  return {
    base: isDeploymentWide ? "/keys" : "/organizations/me/keys",
    isReady: isSettled,
    isDeploymentWide,
  }
}

function fetchAllKeys(base: string, workspaceId?: string): Promise<ApiKey[]> {
  return fetchAllRows<ApiKey>(
    base,
    workspaceId ? { workspace_id: workspaceId } : undefined,
  )
}

// The workspace is part of the key, not just the request: switching workspaces
// has to refetch rather than serve the previous one's keys from cache. Same for
// the two below. An unset id keeps the whole-scope view, which is what the
// organization context and a deployment with no workspace selected still want.
// `enabled` is for a caller that reads keys for something other than showing
// them, and so should not pay the walk until it is on screen.
export function useKeys(workspaceId?: string, enabled = true) {
  const scope = useKeysScope()
  return useQuery({
    queryKey: [KEYS, scope.base, workspaceId ?? null],
    meta: workspaceMeta(workspaceId),
    queryFn: () => fetchAllKeys(scope.base, workspaceId),
    enabled: scope.isReady && enabled,
    staleTime: 60_000,
  })
}

// Create returns the plaintext key exactly once (in `key`); the caller reveals it
// and must never write the response into the query cache. The member surface's
// body is a subset of the operator's (no owner, no budget exemption), which is
// the page's branch to build; the union keeps a member body from being forced
// to carry fields its endpoint refuses to honor.
export function useCreateKey() {
  const queryClient = useQueryClient()
  const scope = useKeysScope()
  return useMutation({
    mutationFn: (body: CreateKeyRequest | CreateOwnKeyRequest) =>
      apiFetch<CreateKeyResponse>(scope.base, {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: [KEYS] }),
  })
}

export function useUpdateKey() {
  const queryClient = useQueryClient()
  const scope = useKeysScope()
  return useMutation({
    mutationFn: ({
      id,
      body,
    }: {
      id: string
      body: UpdateKeyRequest | UpdateOwnKeyRequest
    }) =>
      apiFetch<ApiKey>(`${scope.base}/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: [KEYS] }),
  })
}

// Regenerate: a new secret for the same key row. The old secret stops working
// immediately. Returns the new plaintext once, like create.
export function useRotateKey() {
  const queryClient = useQueryClient()
  const scope = useKeysScope()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<CreateKeyResponse>(
        `${scope.base}/${encodeURIComponent(id)}/rotate`,
        {
          method: "POST",
        },
      ),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: [KEYS] }),
  })
}

export function useDeleteKey() {
  const queryClient = useQueryClient()
  const scope = useKeysScope()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<void>(`${scope.base}/${encodeURIComponent(id)}`, {
        method: "DELETE",
      }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: [KEYS] }),
  })
}

// One page of a service key's end users, oldest first, or the one named by
// `externalId`. A row past the page is asked for so the pager knows whether
// another page follows without a count of every end user on each read.
export function useKeyEndUsers(
  keyId: string,
  page: number,
  pageSize: number,
  externalId: string,
) {
  const scope = useKeysScope()
  return useQuery({
    queryKey: [KEY_END_USERS, scope.base, keyId, page, pageSize, externalId],
    queryFn: async () => {
      const params = new URLSearchParams({
        skip: String(page * pageSize),
        limit: String(pageSize + 1),
      })
      if (externalId) params.set("external_id", externalId)
      const rows = await apiFetch<EndUser[]>(
        `${scope.base}/${encodeURIComponent(keyId)}/end-users?${params}`,
      )
      return { rows: rows.slice(0, pageSize), hasMore: rows.length > pageSize }
    },
    enabled: scope.isReady,
    // Zero on purpose: requests move spend and counts all the time, and access
    // to the key can be taken away, so every opening reads the page again.
    staleTime: 0,
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[2] === keyId ? previous : undefined,
  })
}

// How many end users a service key's cap counts, and the cap. Read fresh on
// every opening for the reason `useKeyEndUsers` gives.
export function useKeyEndUserCount(keyId: string) {
  const scope = useKeysScope()
  return useQuery({
    queryKey: [KEY_END_USERS, scope.base, keyId, "count"],
    queryFn: () =>
      apiFetch<EndUserCount>(
        `${scope.base}/${encodeURIComponent(keyId)}/end-user-count`,
      ),
    enabled: scope.isReady,
    staleTime: 0,
  })
}

// The identity tokens that may stand in for one key's secret. Always the
// organization's route, operator included: a rule added there names any public
// issuer and matches only in the token exchange, where the operator's own
// `/keys` route takes only the deployment's federation_issuers.
function federationRulesPath(keyId: string): string {
  return `/organizations/me/keys/${encodeURIComponent(keyId)}/federation-rules`
}

export function useFederationRules(keyId: string) {
  return useQuery({
    queryKey: [FEDERATION_RULES, keyId],
    queryFn: () => apiFetch<FederationRule[]>(federationRulesPath(keyId)),
  })
}

export function useAddFederationRule(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateFederationRuleRequest) =>
      apiFetch<FederationRule>(federationRulesPath(keyId), {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () =>
      void queryClient.invalidateQueries({
        queryKey: [FEDERATION_RULES, keyId],
      }),
  })
}

export function useDeleteFederationRule(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (ruleId: string) =>
      apiFetch<void>(
        `${federationRulesPath(keyId)}/${encodeURIComponent(ruleId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () =>
      void queryClient.invalidateQueries({
        queryKey: [FEDERATION_RULES, keyId],
      }),
  })
}

const OWN_KEYS_PATH = "/organizations/me/keys"
// The route's own maximum; one page, newest first, is plenty to find a live key.
const OWN_KEYS_PAGE = 1000

/**
 * The caller's own keys in one workspace, from the member surface for everyone,
 * the deployment's operator included: only a caller's own keys are theirs to
 * have exported, and an owner or admin is also listed the organization's
 * service keys there. For a caller that wants a key that already works, not a
 * page of keys.
 */
export function useOwnKeys(workspaceId: string | undefined, enabled: boolean) {
  return useQuery({
    queryKey: [KEYS, OWN_KEYS_PATH, workspaceId, "working"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<ApiKey[]>(
        `${OWN_KEYS_PATH}?${new URLSearchParams({
          workspace_id: workspaceId as string,
          limit: String(OWN_KEYS_PAGE),
        })}`,
      ),
    enabled: enabled && workspaceId !== undefined,
    retry: false,
  })
}

// The budgets endpoint caps `limit` at 1000 server-side; page through it (capped
// like keys/pricing) so a gateway with many budgets can't have rows silently
// vanish, and a backend that ignores `skip` can't spin an unbounded loop.
