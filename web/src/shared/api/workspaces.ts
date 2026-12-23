import {
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"
import type {
  CreateWorkspaceBudgetDefaultRequest,
  CreateWorkspaceRequest,
  SetWorkspaceHostedProviderRequest,
  SetWorkspaceProviderKeyOverrideRequest,
  SetWorkspaceProviderPolicyRequest,
  UpdateWorkspaceBudgetDefaultRequest,
  UpdateWorkspaceRequest,
  Workspace,
  WorkspaceBudgetDefault,
  WorkspaceHostedProvider,
  WorkspaceMember,
  WorkspaceMemberRole,
  WorkspaceProviderFiltersPublic,
  WorkspaceProviderFiltersRequest,
  WorkspaceProviderKeyOverride,
  WorkspaceProviderPolicy,
} from "@/client"
import { apiFetch } from "@/shared/api/client"
import { fetchAllPaged } from "@/shared/api/paging"
import {
  AUTOMATIC_FALLBACKS,
  CATALOG,
  KEYS,
  MODELS,
  NO_RETRY,
  ORGANIZATION_MEMBERS,
  ORGANIZATIONS,
  TRACES,
  WORKSPACES,
  workspaceMeta,
} from "@/shared/api/queryKeys"

export function useWorkspaces(enabled = true) {
  return useQuery({
    queryKey: [WORKSPACES],
    queryFn: () => fetchAllPaged<Workspace>("/workspaces"),
    staleTime: 60_000,
    enabled,
  })
}

// One workspace's row, for a page about that workspace alone, which would
// otherwise walk every page of the list to find it. Nested under the workspaces
// key, so the writes that invalidate the list refresh it too.
export function useWorkspace(workspaceId: string | null, enabled = true) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<Workspace>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}`,
      ),
    enabled: enabled && workspaceId !== null,
    staleTime: 60_000,
  })
}

// One workspace's roster. Nested under the workspaces key so deleting a
// workspace drops its roster with it.
export function useWorkspaceMembers(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "members"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      fetchAllPaged<WorkspaceMember>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/members`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

export function useCreateWorkspace() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateWorkspaceRequest) =>
      apiFetch<Workspace>("/workspaces", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a workspace created
      // here would not be offered and a deleted one would stay selected.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

export function useUpdateWorkspace() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: UpdateWorkspaceRequest }) =>
      apiFetch<Workspace>(`/workspaces/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a workspace created
      // here would not be offered and a deleted one would stay selected.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

export function useDeleteWorkspace() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<void>(`/workspaces/${encodeURIComponent(id)}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a workspace created
      // here would not be offered and a deleted one would stay selected.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

export function useAddWorkspaceMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      userId,
      role,
    }: {
      workspaceId: string
      userId: string
      role: WorkspaceMemberRole
    }) =>
      // The role travels as a query parameter, not a body: that is the wire
      // contract these endpoints were rehomed with.
      apiFetch<WorkspaceMember>(
        `/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}?role=${encodeURIComponent(role)}`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a roster change that moves
      // the caller in or out of a workspace has to refresh it too.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
      // People reads each member's workspaces and role off the roster.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
    },
  })
}

export function useUpdateWorkspaceMemberRole() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      userId,
      role,
    }: {
      workspaceId: string
      userId: string
      role: WorkspaceMemberRole
    }) =>
      apiFetch<WorkspaceMember>(
        `/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}?role=${encodeURIComponent(role)}`,
        { method: "PATCH" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a roster change that moves
      // the caller in or out of a workspace has to refresh it too.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
      // People reads each member's workspaces and role off the roster.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      // The server turns off their keys here on a removal or a change to
      // Viewer, so the key list and counts read again.
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
    },
  })
}

// A workspace's budget-default templates. Nested under the workspaces key so
// deleting a workspace drops them with it, same as `useWorkspaceMembers`.
export function useWorkspaceBudgetDefaults(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "budget-defaults"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      fetchAllPaged<WorkspaceBudgetDefault>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/member-budget-policies`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

/**
 * Every workspace's budget defaults, as one list.
 *
 * A fan-out rather than one call: defaults are only served per workspace
 * (`/workspaces/{id}/member-budget-policies`), and a deployment usually
 * has few workspaces, so N small cached reads beat adding a route. Each shares
 * the cache entry `useWorkspaceBudgetDefaults` uses, so opening a workspace
 * afterwards costs nothing.
 *
 * This is what lets the budgets list say a budget is a workspace's default:
 * without it the page would know the budget and not the assignment.
 */
export function useAllWorkspaceBudgetDefaults(workspaceIds: string[]) {
  return useQueries({
    queries: workspaceIds.map((workspaceId) => ({
      queryKey: [WORKSPACES, workspaceId, "budget-defaults"],
      meta: workspaceMeta(workspaceId),
      queryFn: () =>
        fetchAllPaged<WorkspaceBudgetDefault>(
          `/workspaces/${encodeURIComponent(workspaceId)}/member-budget-policies`,
        ),
      staleTime: 60_000,
    })),
    combine: (results) => ({
      // Paired with its workspace on the way out: a default names a workspace by
      // id, and the caller wants the name.
      data: results.flatMap((result, index) =>
        (result.data ?? []).map((row) => ({
          workspaceId: workspaceIds[index],
          default: row,
        })),
      ),
      // The workspaces whose read succeeded, which tells one with no default
      // from one not heard from yet.
      loaded: workspaceIds.filter((_, index) => results[index]?.isSuccess),
      isLoading: results.some((result) => result.isLoading),
      // The first failure, surfaced rather than swallowed: a rejected read
      // contributes nothing to `data`, so without this the caller cannot tell a
      // workspace with no rows from one whose read failed, and a lost membership
      // or a lost ceiling looks exactly like a deliberate absence.
      error: results.find((result) => result.error)?.error ?? null,
      isSuccess: results.every((result) => result.isSuccess),
    }),
  })
}

export function useCreateWorkspaceBudgetDefault() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      body,
    }: {
      workspaceId: string
      body: CreateWorkspaceBudgetDefaultRequest
    }) =>
      apiFetch<WorkspaceBudgetDefault>(
        `/workspaces/${encodeURIComponent(workspaceId)}/member-budget-policies`,
        { method: "POST", body: JSON.stringify(body) },
      ),
    onSuccess: (_data, { workspaceId }) => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "budget-defaults"],
      })
    },
  })
}

export function useUpdateWorkspaceBudgetDefault() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      defaultId,
      body,
    }: {
      workspaceId: string
      defaultId: string
      body: UpdateWorkspaceBudgetDefaultRequest
    }) =>
      apiFetch<WorkspaceBudgetDefault>(
        `/workspaces/${encodeURIComponent(workspaceId)}/member-budget-policies/${encodeURIComponent(defaultId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: (_data, { workspaceId }) => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "budget-defaults"],
      })
    },
  })
}

export function useDeleteWorkspaceBudgetDefault() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      defaultId,
    }: {
      workspaceId: string
      defaultId: string
    }) =>
      apiFetch<void>(
        `/workspaces/${encodeURIComponent(workspaceId)}/member-budget-policies/${encodeURIComponent(defaultId)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { workspaceId }) => {
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "budget-defaults"],
      })
    },
  })
}

/**
 * One workspace's view of its organization's provider keys.
 *
 * Every non-archived organization key, each carrying this workspace's departure
 * from it: `is_default`/`disabled` are the stored flags, `is_effective_*` the
 * resolution once the provider's other keys are taken into account, and
 * `allowed_models` the narrowing, where empty means every model the key serves
 * rather than none of them. The response names keys by id only, so the caller
 * pairs it with `useOrgProviderKeys` for the provider and the name.
 *
 * Not paged: the route serves the whole set in one body, because it is bounded by
 * the organization's key count rather than by anything a workspace accumulates.
 */
export function useWorkspaceProviderKeys(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "provider-keys"],
    meta: workspaceMeta(workspaceId),
    queryFn: async () =>
      (
        await apiFetch<{ data: WorkspaceProviderKeyOverride[] }>(
          `/workspaces/${encodeURIComponent(workspaceId as string)}/provider-keys`,
        )
      ).data,
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

export function useAllWorkspaceProviderKeys(workspaceIds: string[]) {
  return useQueries({
    queries: workspaceIds.map((workspaceId) => ({
      queryKey: [WORKSPACES, workspaceId, "provider-keys"],
      meta: workspaceMeta(workspaceId),
      queryFn: async () =>
        (
          await apiFetch<{ data: WorkspaceProviderKeyOverride[] }>(
            `/workspaces/${encodeURIComponent(workspaceId)}/provider-keys`,
          )
        ).data,
      staleTime: 60_000,
    })),
    combine: (results) => ({
      // Keyed by workspace, and only for a read that answered: a workspace whose
      // read failed is absent rather than empty, because an empty list is the
      // answer "this organization holds no keys" and a caller must not show a
      // refusal as one.
      data: new Map(
        results.flatMap((result, index) =>
          result.data === undefined
            ? []
            : [[workspaceIds[index], result.data] as const],
        ),
      ),
      isLoading: results.some((result) => result.isLoading),
      // The first failure, surfaced rather than swallowed, as the fan-outs
      // above do.
      error: results.find((result) => result.error)?.error ?? null,
    }),
  })
}

// Pinning a key clears whichever of the provider's other keys this workspace had
// pinned, and disabling one deletes its model allow-list server-side, so every
// write here re-reads the workspace's whole provider-key subtree rather than
// patching the row it acted on. The catalog follows too: the Models page lists
// what the selected workspace may call, which these writes change.
function invalidateWorkspaceProviderKeys(
  queryClient: ReturnType<typeof useQueryClient>,
  workspaceId: string,
): void {
  void queryClient.invalidateQueries({
    queryKey: [WORKSPACES, workspaceId, "provider-keys"],
  })
  void queryClient.invalidateQueries({ queryKey: [MODELS] })
  void queryClient.invalidateQueries({ queryKey: [CATALOG] })
  void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
}

export function useSetWorkspaceProviderKeyOverride() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      keyId,
      body,
    }: {
      workspaceId: string
      keyId: string
      body: SetWorkspaceProviderKeyOverrideRequest
    }) =>
      apiFetch<WorkspaceProviderKeyOverride>(
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-keys/${encodeURIComponent(keyId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceProviderKeys(queryClient, workspaceId),
  })
}

/** Drop the override entirely, so the workspace inherits the organization again. */
export function useResetWorkspaceProviderKeyOverride() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      keyId,
    }: {
      workspaceId: string
      keyId: string
    }) =>
      apiFetch<{ message: string }>(
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-keys/${encodeURIComponent(keyId)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceProviderKeys(queryClient, workspaceId),
  })
}

export function useAddWorkspaceProviderKeyModel() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      keyId,
      model,
    }: {
      workspaceId: string
      keyId: string
      model: string
    }) =>
      apiFetch<{ message: string }>(
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-keys/${encodeURIComponent(keyId)}/models`,
        { method: "POST", body: JSON.stringify({ model }) },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceProviderKeys(queryClient, workspaceId),
  })
}

export function useRemoveWorkspaceProviderKeyModel() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      keyId,
      model,
    }: {
      workspaceId: string
      keyId: string
      model: string
    }) =>
      apiFetch<{ message: string }>(
        // The model id is the last path segment and the route declares it
        // `:path`, so a provider that spells one with a slash still addresses
        // its own row: the escape survives the match and the gateway unquotes it.
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-keys/${encodeURIComponent(keyId)}/models/${encodeURIComponent(model)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceProviderKeys(queryClient, workspaceId),
  })
}

/**
 * One workspace's view of the hosted providers its organization may use.
 *
 * Every provider the deployment serves the organization, each with this
 * workspace's rule on it. Not paged, for the reason `useWorkspaceProviderKeys`
 * is not: the set is bounded by what the deployment hosts.
 */
export function useWorkspaceHostedProviders(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "hosted-providers"],
    meta: workspaceMeta(workspaceId),
    queryFn: async () =>
      (
        await apiFetch<{ data: WorkspaceHostedProvider[] }>(
          `/workspaces/${encodeURIComponent(workspaceId as string)}/hosted-providers`,
        )
      ).data,
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

// A hosted rule narrows what the workspace's callers can see as well as call,
// so a write also refreshes the model lists that read through it.
function invalidateWorkspaceHostedProviders(
  queryClient: ReturnType<typeof useQueryClient>,
  workspaceId: string,
): void {
  void queryClient.invalidateQueries({
    queryKey: [WORKSPACES, workspaceId, "hosted-providers"],
  })
  void queryClient.invalidateQueries({ queryKey: [MODELS] })
  void queryClient.invalidateQueries({ queryKey: [CATALOG] })
  void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
}

/** What the workspace requires of every provider serving it. */
export function useWorkspaceProviderPolicy(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "provider-policy"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceProviderPolicy>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/provider-policy`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
    // Another tab can save the policy; the app turns focus refetches off.
    refetchOnWindowFocus: "always",
  })
}

/**
 * Set what the workspace requires of every provider serving it: zero data
 * retention, and the data locations a hosted provider must declare. Anything
 * left out keeps what is stored, so one control never writes another's value
 * back. For the location list, null accepts any location and an empty list
 * none.
 */
export function useSetWorkspaceProviderPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      requireZeroDataRetention,
      allowedDataLocations,
    }: {
      workspaceId: string
      requireZeroDataRetention?: boolean
      allowedDataLocations?: string[] | null
    }) =>
      apiFetch<WorkspaceProviderPolicy>(
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-policy`,
        {
          method: "PUT",
          body: JSON.stringify({
            ...(requireZeroDataRetention === undefined
              ? {}
              : { require_zero_data_retention: requireZeroDataRetention }),
            ...(allowedDataLocations === undefined
              ? {}
              : { allowed_data_locations: allowedDataLocations }),
          } satisfies SetWorkspaceProviderPolicyRequest),
        },
      ),
    onSuccess: (policy, { workspaceId }) => {
      // The answer is the stored policy, so the page shows it at once rather
      // than offering an edit built on the one before it.
      queryClient.setQueryData(
        [WORKSPACES, workspaceId, "provider-policy"],
        policy,
      )
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "provider-policy"],
      })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
      void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
    },
  })
}

/** Switch a hosted provider off for the workspace, or narrow it to `models`. */
export function useSetWorkspaceHostedProvider() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      provider,
      body,
    }: {
      workspaceId: string
      provider: string
      body: SetWorkspaceHostedProviderRequest
    }) =>
      apiFetch<WorkspaceHostedProvider>(
        `/workspaces/${encodeURIComponent(workspaceId)}/hosted-providers/${encodeURIComponent(provider)}`,
        { method: "PUT", body: JSON.stringify(body) },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceHostedProviders(queryClient, workspaceId),
  })
}

/** Drop the workspace's rule, so it inherits the hosted provider whole again. */
export function useResetWorkspaceHostedProvider() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      provider,
    }: {
      workspaceId: string
      provider: string
    }) =>
      apiFetch<WorkspaceHostedProvider>(
        `/workspaces/${encodeURIComponent(workspaceId)}/hosted-providers/${encodeURIComponent(provider)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { workspaceId }) =>
      invalidateWorkspaceHostedProviders(queryClient, workspaceId),
  })
}

// The guardrails the caller's organization mandates over its workspaces. A
// small hand-edited list rather than a growing table, but paged through like
// the rest of the tenancy surface so a backend that ignored `skip` cannot spin
// this either.

export function useRemoveWorkspaceMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      userId,
    }: {
      workspaceId: string
      userId: string
    }) =>
      apiFetch<void>(
        `/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a roster change that moves
      // the caller in or out of a workspace has to refresh it too.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
      // People reads each member's workspaces and role off the roster.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      // The server turns off their keys here on a removal or a change to
      // Viewer, so the key list and counts read again.
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
    },
  })
}

// Keeping what a workspace's agent sessions were about. A switch of its own
// rather than part of the edit form's save: it takes effect when flipped.
export function useSetWorkspaceTraceContent() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      id,
      ...switches
    }: {
      id: string
      trace_content_enabled?: boolean
      trace_content_tool_output?: boolean
    }) =>
      apiFetch<Workspace>(`/workspaces/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify(switches),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
    },
  })
}

// Whether the workspace's keys may name MCP servers by URL in a request, beside
// the stored servers whose access lists the workspace controls. A switch, like
// the one above: it takes effect when flipped.
export function useSetWorkspaceRequestMcpServers() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, allowed }: { id: string; allowed: boolean }) =>
      apiFetch<Workspace>(`/workspaces/${encodeURIComponent(id)}`, {
        method: "PATCH",
        body: JSON.stringify({ request_mcp_servers_allowed: allowed }),
      }),
    // Exact, so the workspace's members, budget defaults and provider keys
    // nested under it are not refetched for a switch that moves none of them.
    onSuccess: (workspace) => {
      queryClient.setQueryData([WORKSPACES, workspace.id], workspace)
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES],
        exact: true,
      })
    },
  })
}

// Deletes what the workspace's sessions were about; the sessions stay.
export function useDeleteWorkspaceTraceContent() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<void>(`/workspaces/${encodeURIComponent(id)}/trace-content`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [TRACES] })
    },
  })
}

/** A workspace's provider and model maker lists, with its organization's read-only. */
export function useWorkspaceProviderFilters(workspaceId: string | null) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [WORKSPACES, workspaceId, "provider-filters"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceProviderFiltersPublic>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/provider-filters`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
    // Another tab can save the lists; the app turns focus refetches off.
    refetchOnWindowFocus: "always",
  })
}

export function useSetWorkspaceProviderFilters(workspaceId: string) {
  const queryClient = useQueryClient()
  const queryKey = [WORKSPACES, workspaceId, "provider-filters"]
  return useMutation({
    mutationFn: (body: WorkspaceProviderFiltersRequest) =>
      apiFetch<WorkspaceProviderFiltersPublic>(
        `/workspaces/${encodeURIComponent(workspaceId)}/provider-filters`,
        { method: "PUT", body: JSON.stringify(body) },
      ),
    onError: () => {
      void queryClient.invalidateQueries({ queryKey })
    },
    onSuccess: (filters, body) => {
      queryClient.setQueryData<WorkspaceProviderFiltersPublic>(
        queryKey,
        (current) =>
          body.expected_version && current?.version !== body.expected_version
            ? current
            : filters,
      )
      void queryClient.invalidateQueries({ queryKey })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
      void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
    },
  })
}
