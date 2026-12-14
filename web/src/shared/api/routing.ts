import {
  useIsFetching,
  useIsMutating,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"
import type {
  AliasResponse,
  AutomaticFallbacksResponse,
  CreateAliasRequest,
  ExplainPolicyRequest,
  ExplainPolicyResponse,
  RoutingPolicyResponse,
  SetRoutingPolicyRequest,
} from "@/client"
import { apiFetch } from "@/shared/api/client"
import { useDeploymentOperator } from "@/shared/api/organizations"
import {
  ALIASES,
  AUTOMATIC_FALLBACKS,
  CATALOG,
  MODELS,
  ROUTING_EXPLAIN,
  ROUTING_POLICIES,
  workspaceMeta,
} from "@/shared/api/queryKeys"

// Which of the two routing surfaces this caller may read, the `useKeysScope`
// construction over the same pair of endpoints. `/routing/policies` and
// `/aliases` are deployment-wide and refuse anyone who does not operate the
// deployment; the `/organizations/me/*` two answer the same shapes for the
// caller's own organization (otari-ai#1942, otari-ai#1969). The bases are part
// of every query key they feed, so a demotion cannot serve the wider list from
// cache, and an errored context takes the wider one, as every operator gate
// does (`useDeploymentOperator`).
export function useRoutingScope(): {
  policies: string
  aliases: string
  isReady: boolean
} {
  const { isOperator: isDeploymentWide, isSettled } = useDeploymentOperator()
  return {
    policies: isDeploymentWide
      ? "/routing/policies"
      : "/organizations/me/routing-policies",
    aliases: isDeploymentWide ? "/aliases" : "/organizations/me/aliases",
    isReady: isSettled,
  }
}

function inWorkspace(base: string, workspaceId?: string): string {
  return workspaceId
    ? `${base}?workspace_id=${encodeURIComponent(workspaceId)}`
    : base
}

// The scope query a deployment-wide delete carries. Only a null or absent
// `userId` means workspace-wide, checked explicitly because "" is a legal user
// id and treating it as workspace-wide would delete the wrong row.
function deploymentScope(
  userId?: string | null,
  workspaceId?: string | null,
): string {
  const parts: string[] = []
  if (userId != null) parts.push(`user_id=${encodeURIComponent(userId)}`)
  if (workspaceId != null)
    parts.push(`workspace_id=${encodeURIComponent(workspaceId)}`)
  return parts.length === 0 ? "" : `?${parts.join("&")}`
}

// The workspace is part of the key, not just the request, so switching
// workspaces refetches rather than serving the previous one's rows. An unset id
// keeps the whole-scope view, which is what a caller who belongs to no
// workspace, and every read that wants the catalog rather than one workspace's
// management list, still wants.
export function useAliases(workspaceId?: string) {
  const scope = useRoutingScope()
  return useQuery({
    queryKey: [ALIASES, scope.aliases, workspaceId ?? null],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<AliasResponse[]>(inWorkspace(scope.aliases, workspaceId)),
    staleTime: 60_000,
    enabled: scope.isReady,
  })
}

export function useRoutingPolicies(workspaceId?: string) {
  const scope = useRoutingScope()
  return useQuery({
    queryKey: [ROUTING_POLICIES, scope.policies, workspaceId ?? null],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<RoutingPolicyResponse[]>(
        inWorkspace(scope.policies, workspaceId),
      ),
    staleTime: 60_000,
    enabled: scope.isReady,
  })
}

// What a policy compiles to, without dispatching anything. A read, though it is
// a POST, so it is a query: the body is the whole key, and a changed spec or
// simulated budget compiles again.
export function useExplainPolicy(body: ExplainPolicyRequest, enabled: boolean) {
  const scope = useRoutingScope()
  const path = `${scope.policies}/explain`
  return useQuery({
    queryKey: [ROUTING_EXPLAIN, path, body],
    meta: workspaceMeta(body.workspace_id),
    queryFn: () =>
      apiFetch<ExplainPolicyResponse>(path, {
        method: "POST",
        body: JSON.stringify(body),
      }),
    placeholderData: (previous) => previous,
    enabled: enabled && scope.isReady,
  })
}

// The models the caller's organization used in the last 30 days, each with the
// offerings its catalog ID tries in order. One endpoint for every caller: the
// server scopes the traffic to the workspaces the caller may see, and
// `workspaceId` keeps only the offerings that workspace may call, and `null`
// holds the read until the workspace is known (`useNarrowingWorkspace`).
export function useAutomaticFallbacks(workspaceId: string | null = "") {
  return useQuery({
    queryKey: [AUTOMATIC_FALLBACKS, workspaceId ?? ""],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<AutomaticFallbacksResponse>(
        workspaceId
          ? `/organizations/me/automatic-fallbacks?workspace_id=${encodeURIComponent(workspaceId)}`
          : "/organizations/me/automatic-fallbacks",
      ),
    staleTime: 60_000,
    enabled: workspaceId !== null,
  })
}

// Whether a routing write or a refetch of the routing lists is in flight, so a
// form that writes a whole policy from the cached copy can wait for it.
export function useRoutingSyncing(): boolean {
  const writing =
    useIsMutating({ mutationKey: [ROUTING_POLICIES] }) +
    useIsMutating({ mutationKey: [ALIASES] })
  const refetching =
    useIsFetching({ queryKey: [ROUTING_POLICIES] }) +
    useIsFetching({ queryKey: [ALIASES] })
  return writing + refetching > 0
}

export function useSetRoutingPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: [ROUTING_POLICIES],
    mutationFn: (body: SetRoutingPolicyRequest) =>
      apiFetch<RoutingPolicyResponse>("/routing/policies", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ROUTING_POLICIES] })
      void queryClient.invalidateQueries({ queryKey: [ROUTING_EXPLAIN] })
      // A policy is listed as a model, so the catalog changes too.
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
    },
  })
}

export function useDeleteRoutingPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    // Scoped like an alias delete: the same name can exist globally and per user,
    // so a delete must say which. Only a null/absent userId means global, checked
    // explicitly because "" is a legal user id. The workspace travels too, or the
    // route falls back to the deployment's default one and deletes a row the page
    // is not showing.
    mutationFn: ({
      name,
      userId,
      workspaceId,
    }: {
      name: string
      userId?: string | null
      workspaceId?: string | null
    }) =>
      apiFetch<void>(
        `/routing/policies/${encodeURIComponent(name)}${deploymentScope(userId, workspaceId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ROUTING_POLICIES] })
      void queryClient.invalidateQueries({ queryKey: [ROUTING_EXPLAIN] })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
    },
  })
}

/**
 * The four tenant-scoped writers behind the Build pages' Edit for admins.
 *
 * Each is its operator sibling above with one difference the server insists on:
 * the workspace is named rather than defaulted, because the deployment's default
 * workspace is not the caller's organization's to write into (otari-ai#1969).
 * `user_id` has no counterpart here at all: an organization's entries are
 * workspace-wide.
 *
 * Both list keys carry their surface and their workspace as trailing segments,
 * so invalidating the head of each covers whichever one this caller is reading.
 */
function invalidateRoutingLists(
  queryClient: ReturnType<typeof useQueryClient>,
) {
  void queryClient.invalidateQueries({ queryKey: [ROUTING_POLICIES] })
  void queryClient.invalidateQueries({ queryKey: [ROUTING_EXPLAIN] })
  void queryClient.invalidateQueries({ queryKey: [ALIASES] })
  // A policy and an alias are both listed as models, so the catalog changes too.
  void queryClient.invalidateQueries({ queryKey: [MODELS] })
  void queryClient.invalidateQueries({ queryKey: [CATALOG] })
}

export function useSetOrganizationRoutingPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: [ROUTING_POLICIES],
    mutationFn: (body: SetRoutingPolicyRequest & { workspace_id: string }) =>
      apiFetch<RoutingPolicyResponse>("/organizations/me/routing-policies", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateRoutingLists(queryClient),
  })
}

export function useDeleteOrganizationRoutingPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      name,
      workspaceId,
    }: {
      name: string
      workspaceId: string
    }) =>
      apiFetch<void>(
        `/organizations/me/routing-policies/${encodeURIComponent(name)}?workspace_id=${encodeURIComponent(workspaceId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => invalidateRoutingLists(queryClient),
  })
}

export function useCreateOrganizationAlias() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: [ALIASES],
    mutationFn: (body: CreateAliasRequest & { workspace_id: string }) =>
      apiFetch<AliasResponse>("/organizations/me/aliases", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateRoutingLists(queryClient),
  })
}

export function useDeleteOrganizationAlias() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      name,
      workspaceId,
    }: {
      name: string
      workspaceId: string
    }) =>
      apiFetch<void>(
        `/organizations/me/aliases/${encodeURIComponent(name)}?workspace_id=${encodeURIComponent(workspaceId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => invalidateRoutingLists(queryClient),
  })
}

export function useCreateAlias() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: [ALIASES],
    mutationFn: (body: CreateAliasRequest) =>
      apiFetch<AliasResponse>("/aliases", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ALIASES] })
      // An alias is listed as a model, so the catalog changes too.
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
    },
  })
}

export function useDeleteAlias() {
  const queryClient = useQueryClient()
  return useMutation({
    // Scoped: the same name can exist globally and per user, so deleting one
    // must name which. Only a null/absent userId means global; the check is
    // explicit rather than truthy because "" is a legal user id, and treating it
    // as global would delete the wrong row.
    mutationFn: ({
      name,
      userId,
      workspaceId,
    }: {
      name: string
      userId?: string | null
      workspaceId?: string | null
    }) =>
      apiFetch<void>(
        `/aliases/${encodeURIComponent(name)}${deploymentScope(userId, workspaceId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ALIASES] })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
    },
  })
}

// `enabled` is the `useToolSettings` composition: the read is
// deployment-operator-only, so a tenant-facing page declines to ask.
