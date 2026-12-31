import {
  keepPreviousData,
  type QueryClient,
  useIsFetching,
  useIsMutating,
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"
import type {
  CheckWorkspaceMcpServerRequest,
  CreatedSearchTool,
  CreateOrganizationGuardrailRequest,
  CreateSearchToolRequest,
  CreateWorkspaceMcpServerGrantsRequest,
  CreateWorkspaceMcpServerRequest,
  GuardrailCatalog,
  McpConnectionCompleted,
  McpConnectionStarted,
  McpConnections,
  McpServerConnections,
  OrganizationGuardrail,
  OrganizationGuardrailTestResult,
  SandboxCredentialPublic,
  SandboxCredentialRequest,
  SearchProviderInfo,
  SearchToolsResponse,
  SearchToolTestRequest,
  SearchToolTestResponse,
  SetWorkspaceMcpServerOverrideRequest,
  StoredSearchTool,
  StoredSearchToolTestRequest,
  TestOrganizationGuardrailRequest,
  TestServiceResponse,
  ToolSettingsResponse,
  ToolsResponse,
  UpdateOrganizationGuardrailRequest,
  UpdateSearchToolRequest,
  UpdateToolSettingsRequest,
  UpdateWorkspaceCodeExecutionPolicyRequest,
  UpdateWorkspaceMcpServerRequest,
  UpdateWorkspaceWebSearchConfigRequest,
  WorkspaceCodeExecutionPolicy,
  WorkspaceMcpServer,
  WorkspaceMcpServerAccess,
  WorkspaceMcpServerAccessCheck,
  WorkspaceMcpServerHealth,
  WorkspaceMcpServerKeyAccess,
  WorkspaceMcpServerLogo,
  WorkspaceMcpServerLogos,
  WorkspaceMcpServerMyTools,
  WorkspaceMcpServers,
  WorkspaceWebSearchConfig,
} from "@/client"
import { apiFetch } from "@/shared/api/client"
import { invalidateWorkspaceMcpCatalog } from "@/shared/api/mcpCatalog"
import {
  invalidateEveryWorkspaceMcpView,
  invalidateMcpServers,
  type McpServerScope,
  mcpScopeMeta,
  mcpServerConnectionsKey,
  mcpServerKey,
  mcpServerPath,
  mcpServersKey,
  mcpServersPath,
  ORGANIZATION_MCP_SCOPE,
  workspaceMcpScope,
} from "@/shared/api/mcpServerScope"
import { fetchAllPaged } from "@/shared/api/paging"
import {
  GUARDRAIL_PROFILES,
  MCP_SERVER_REQUESTS,
  ORGANIZATION_GUARDRAILS,
  PLAYGROUND,
  SEARCH_PROVIDERS,
  SEARCH_TOOLS,
  TOOL_SETTINGS,
  TOOLS,
  WORKSPACES,
  workspaceMeta,
} from "@/shared/api/queryKeys"

export function useToolSettings(enabled = true) {
  return useQuery({
    queryKey: [TOOL_SETTINGS],
    queryFn: () => apiFetch<ToolSettingsResponse>("/tool-settings"),
    staleTime: 60_000,
    enabled,
  })
}

// The declaration forms this deployment honors. Depends on tool settings
// (interception, the backend URLs), so a settings save invalidates it.
export function useTools(enabled = true) {
  return useQuery({
    queryKey: [TOOLS],
    queryFn: () => apiFetch<ToolsResponse>("/tools"),
    staleTime: 60_000,
    enabled,
  })
}

export function useUpdateToolSettings() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: UpdateToolSettingsRequest) =>
      apiFetch<ToolSettingsResponse>("/tool-settings", {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: (data) => {
      queryClient.setQueryData([TOOL_SETTINGS], data)
      // Toggling interception or clearing a backend URL changes which
      // declarations the gateway accepts, so the "how to call" card must refetch.
      void queryClient.invalidateQueries({ queryKey: [TOOLS] })
      invalidateWorkspaceToolAnswers(queryClient)
      // A searxng search tool with no api_base of its own inherits web_search_url,
      // which this PATCH may have just changed, so the endpoint a blank box
      // resolves to (and whether one is required at all) has to be re-read.
      void queryClient.invalidateQueries({ queryKey: [SEARCH_PROVIDERS] })
      // Same reasoning one service over: the guardrail catalog is whatever the
      // host `guardrails_url` names answered with, so pointing that field at a
      // different sidecar changes which profiles exist.
      void queryClient.invalidateQueries({ queryKey: [GUARDRAIL_PROFILES] })
    },
  })
}

// The key a hosted sandbox provider leases with. Never read back: the answer is
// where it comes from and its last four, which the settings query carries.
function useSandboxCredentialWrite<TVariables>(
  request: (variables: TVariables) => Promise<SandboxCredentialPublic>,
) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: request,
    onSuccess: (credential) => {
      queryClient.setQueryData<ToolSettingsResponse>([TOOL_SETTINGS], (old) =>
        old ? { ...old, sandbox_credential: credential } : old,
      )
      // A hosted sandbox runs only with a key.
      void queryClient.invalidateQueries({ queryKey: [TOOLS] })
      invalidateWorkspaceToolAnswers(queryClient)
    },
  })
}

export function useSetSandboxCredential() {
  return useSandboxCredentialWrite((body: SandboxCredentialRequest) =>
    apiFetch<SandboxCredentialPublic>("/tool-settings/sandbox/credential", {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  )
}

export function useClearSandboxCredential() {
  return useSandboxCredentialWrite(() =>
    apiFetch<SandboxCredentialPublic>("/tool-settings/sandbox/credential", {
      method: "DELETE",
    }),
  )
}

function fetchSearchTools(kind: "search" | "fetch", skip = 0, limit?: number) {
  const params = new URLSearchParams()
  if (kind === "fetch") params.set("kind", kind)
  if (skip) params.set("skip", String(skip))
  if (limit !== undefined) params.set("limit", String(limit))
  return apiFetch<SearchToolsResponse>(
    params.size ? `/search-tools?${params}` : "/search-tools",
  )
}

export function useSearchToolsPage(
  kind: "search" | "fetch",
  { page, pageSize }: { page: number; pageSize: number },
  enabled: boolean,
) {
  return useQuery({
    queryKey: [SEARCH_TOOLS, kind, page, pageSize],
    queryFn: () => fetchSearchTools(kind, page * pageSize, pageSize),
    staleTime: 60_000,
    placeholderData: keepPreviousData,
    enabled,
  })
}

// The tool dialogs need the full inventory for name suggestions and provider warnings.
export function useSearchTools(
  kind: "search" | "fetch" = "search",
  enabled = true,
) {
  return useQuery({
    queryKey: [SEARCH_TOOLS, kind],
    queryFn: async (): Promise<SearchToolsResponse> => {
      let page = await fetchSearchTools(kind)
      const stored = new Map(page.stored.map((tool) => [tool.name, tool]))
      let skip = 0
      while (page.has_more) {
        if (page.stored.length === 0) {
          throw new Error("The gateway returned an empty page of stored tools.")
        }
        skip += page.stored.length
        page = await fetchSearchTools(kind, skip)
        for (const tool of page.stored) stored.set(tool.name, tool)
      }
      return {
        stored: [...stored.values()],
        config: page.config.map((tool) =>
          stored.has(tool.name) ? { ...tool, shadowed: true } : tool,
        ),
        stored_total: stored.size,
        has_more: false,
      }
    },
    staleTime: 60_000,
    enabled,
  })
}

// Which search or fetch providers this build supports, what each one needs and
// the options it takes, so the add form asks only for what the provider
// requires. Keyed by kind under `SEARCH_PROVIDERS`, so `useUpdateToolSettings`'s
// invalidation reaches both: a `searxng` tool's inherited endpoint follows
// `web_search_url`.
export function useSearchProviders(
  kind: "search" | "fetch" = "search",
  enabled = true,
) {
  return useQuery({
    queryKey: [SEARCH_PROVIDERS, kind],
    queryFn: () =>
      apiFetch<SearchProviderInfo[]>(
        kind === "search"
          ? "/search-tools/providers"
          : "/search-tools/providers?kind=fetch",
      ),
    staleTime: 300_000,
    enabled,
  })
}

// A create can store `web_search_default_tool` (the pin its `notice` reports)
// and can turn the model's search on, so the settings and the tool list are
// read again with the tools; the catalog lists each provider's tools by name.
export function useCreateSearchTool() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateSearchToolRequest) =>
      apiFetch<CreatedSearchTool>("/search-tools", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [SEARCH_TOOLS] })
      void queryClient.invalidateQueries({ queryKey: [SEARCH_PROVIDERS] })
      void queryClient.invalidateQueries({ queryKey: [TOOL_SETTINGS] })
      void queryClient.invalidateQueries({ queryKey: [TOOLS] })
      invalidateWorkspaceToolAnswers(queryClient)
    },
  })
}

export function useUpdateSearchTool() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      name,
      body,
    }: {
      name: string
      body: UpdateSearchToolRequest
    }) =>
      apiFetch<StoredSearchTool>(`/search-tools/${encodeURIComponent(name)}`, {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [SEARCH_TOOLS] })
      void queryClient.invalidateQueries({ queryKey: [SEARCH_PROVIDERS] })
    },
  })
}

// A default that names the deleted tool reads as unset, so the settings are
// read again with the tools.
export function useDeleteSearchTool() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (name: string) =>
      apiFetch<void>(`/search-tools/${encodeURIComponent(name)}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [SEARCH_TOOLS] })
      void queryClient.invalidateQueries({ queryKey: [SEARCH_PROVIDERS] })
      void queryClient.invalidateQueries({ queryKey: [TOOL_SETTINGS] })
      void queryClient.invalidateQueries({ queryKey: [TOOLS] })
      invalidateWorkspaceToolAnswers(queryClient)
    },
  })
}

// One search or one fetch through a configuration that is not saved yet.
// Read-only, so it invalidates nothing.
export function useTestUnsavedSearchTool() {
  return useMutation({
    mutationFn: (body: SearchToolTestRequest) =>
      apiFetch<SearchToolTestResponse>("/search-tools/test", {
        method: "POST",
        body: JSON.stringify(body),
      }),
  })
}

// One search or one fetch through a configured or stored tool, `builtin_fetch`
// included. Read-only, so it invalidates nothing.
export function useTestSearchTool() {
  return useMutation({
    mutationFn: ({
      name,
      body,
    }: {
      name: string
      body: StoredSearchToolTestRequest
    }) =>
      apiFetch<SearchToolTestResponse>(
        `/search-tools/${encodeURIComponent(name)}/test`,
        { method: "POST", body: JSON.stringify(body) },
      ),
  })
}

// Probe a (typically unsaved) service URL for reachability. Read-only, so it
// invalidates nothing.
export function useTestService() {
  return useMutation({
    mutationFn: ({ service, url }: { service: string; url: string }) =>
      apiFetch<TestServiceResponse>(
        `/tool-settings/${encodeURIComponent(service)}/test`,
        {
          method: "POST",
          body: JSON.stringify({ url }),
        },
      ),
  })
}

// The pricing endpoint caps `limit` at 1000 server-side, so page through it
// rather than truncating: a gateway with a long price history could otherwise
// have older rows silently vanish from the models table.

// The profiles an organization guardrail may name, and the validate_kwargs each
// one takes. Read from the guardrails service through the gateway, so an
// unreachable or unconfigured service resolves to `available: false` with a
// reason rather than to a query error: the form falls back to naming a profile
// by hand and has to render either way.
//
// Longer-lived than the tool settings beside it, because the answer only changes
// when the operator edits the sidecar's own YAML and restarts it, which is not
// something the dashboard can do. The window `useSearchProviders` takes, for the
// reason it takes it.
export function useGuardrailProfiles(enabled = true) {
  return useQuery({
    queryKey: [GUARDRAIL_PROFILES],
    queryFn: () =>
      apiFetch<GuardrailCatalog>("/tool-settings/guardrails/profiles"),
    staleTime: 300_000,
    enabled,
  })
}

export function useOrganizationGuardrails(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATION_GUARDRAILS],
    queryFn: () =>
      fetchAllPaged<OrganizationGuardrail>("/organizations/me/guardrails"),
    staleTime: 60_000,
    enabled,
  })
}

export function useCreateOrganizationGuardrail() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateOrganizationGuardrailRequest) =>
      apiFetch<OrganizationGuardrail>("/organizations/me/guardrails", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_GUARDRAILS],
      })
    },
  })
}

export function useUpdateOrganizationGuardrail() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      guardrailId,
      body,
    }: {
      guardrailId: string
      body: UpdateOrganizationGuardrailRequest
    }) =>
      apiFetch<OrganizationGuardrail>(
        `/organizations/me/guardrails/${encodeURIComponent(guardrailId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_GUARDRAILS],
      })
    },
  })
}

export function useTestOrganizationGuardrail() {
  return useMutation({
    mutationFn: ({
      guardrailId,
      body,
    }: {
      guardrailId: string
      body: TestOrganizationGuardrailRequest
    }) =>
      apiFetch<OrganizationGuardrailTestResult>(
        `/organizations/me/guardrails/${encodeURIComponent(guardrailId)}/test`,
        { method: "POST", body: JSON.stringify(body) },
      ),
  })
}

export function useDeleteOrganizationGuardrail() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (guardrailId: string) =>
      apiFetch<{ message: string }>(
        `/organizations/me/guardrails/${encodeURIComponent(guardrailId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_GUARDRAILS],
      })
    },
  })
}

/**
 * Seeds a policy row with what a write to it answered. A read sent before the
 * write could still land after it and put the old row back, so it is dropped.
 */
async function storePolicyRow(
  queryClient: QueryClient,
  workspaceId: string,
  row: "code-execution-policy" | "web-search",
  data: unknown,
) {
  const queryKey = [WORKSPACES, workspaceId, row]
  await queryClient.cancelQueries({ queryKey })
  queryClient.setQueryData(queryKey, data)
  // What the workspace's requests may use follows the stored row.
  void queryClient.invalidateQueries({
    queryKey: playgroundToolsKey(workspaceId),
  })
}

export function useWorkspaceCodeExecutionPolicy(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "code-execution-policy"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceCodeExecutionPolicy>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/code-execution-policy`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

/** The stored policy as last read or written, for building a PUT body. */
export const workspaceCodeExecutionPolicyRow = (
  queryClient: QueryClient,
  workspaceId: string | null,
): WorkspaceCodeExecutionPolicy | undefined =>
  workspaceId === null
    ? undefined
    : queryClient.getQueryData<WorkspaceCodeExecutionPolicy>([
        WORKSPACES,
        workspaceId,
        "code-execution-policy",
      ])

export function useSetWorkspaceCodeExecutionPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      body,
    }: {
      workspaceId: string
      body: UpdateWorkspaceCodeExecutionPolicyRequest
    }) =>
      apiFetch<WorkspaceCodeExecutionPolicy>(
        `/workspaces/${encodeURIComponent(workspaceId)}/code-execution-policy`,
        { method: "PUT", body: JSON.stringify(body) },
      ),
    onSuccess: (data, { workspaceId }) =>
      storePolicyRow(queryClient, workspaceId, "code-execution-policy", data),
  })
}

// Drops the row, which returns the workspace to the deployment's own behavior.
// Not the same as saving `enabled: true`: that is a stored decision not to
// narrow, while this is no decision at all.
export function useClearWorkspaceCodeExecutionPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ workspaceId }: { workspaceId: string }) =>
      apiFetch<WorkspaceCodeExecutionPolicy>(
        `/workspaces/${encodeURIComponent(workspaceId)}/code-execution-policy`,
        { method: "DELETE" },
      ),
    onSuccess: (data, { workspaceId }) =>
      storePolicyRow(queryClient, workspaceId, "code-execution-policy", data),
  })
}

// A workspace's web-search configuration over the deployment-wide backend. One
// object or none, so it is a plain read rather than a paged list, and it is
// nested under the workspaces key for the same reason the code-execution policy
// next door is.
export function useWorkspaceWebSearchConfig(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "web-search"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceWebSearchConfig>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/web-search`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

/** The stored config as last read or written, for building a PUT body. */
export const workspaceWebSearchConfigRow = (
  queryClient: QueryClient,
  workspaceId: string | null,
): WorkspaceWebSearchConfig | undefined =>
  workspaceId === null
    ? undefined
    : queryClient.getQueryData<WorkspaceWebSearchConfig>([
        WORKSPACES,
        workspaceId,
        "web-search",
      ])

export function useSetWorkspaceWebSearchConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      body,
    }: {
      workspaceId: string
      body: UpdateWorkspaceWebSearchConfigRequest
    }) =>
      apiFetch<WorkspaceWebSearchConfig>(
        `/workspaces/${encodeURIComponent(workspaceId)}/web-search`,
        { method: "PUT", body: JSON.stringify(body) },
      ),
    onSuccess: (data, { workspaceId }) =>
      storePolicyRow(queryClient, workspaceId, "web-search", data),
  })
}

// Drops the row, which returns the workspace to the deployment's own behavior.
// Not the same as saving `enabled: true`: that is a stored decision not to
// narrow, while this is no decision at all.
export function useClearWorkspaceWebSearchConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ workspaceId }: { workspaceId: string }) =>
      apiFetch<WorkspaceWebSearchConfig>(
        `/workspaces/${encodeURIComponent(workspaceId)}/web-search`,
        { method: "DELETE" },
      ),
    onSuccess: (data, { workspaceId }) =>
      storePolicyRow(queryClient, workspaceId, "web-search", data),
  })
}

// A workspace's MCP servers. A list rather than the single row the two config
// planes beside it hold, and nested under the workspaces key for the same
// reason they are.
//
// One request, at the endpoint's own documented ceiling, rather than a paged
// walk: the service caps how many servers a workspace may hold well below this,
// so a second page cannot exist. The ceiling is the route's (`le=1000`), not a
// copy of that cap, so this stays right if the cap moves.
const MCP_SERVERS_PAGE_SIZE = 1000

export function useWorkspaceMcpServers(workspaceId: string | null) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "mcp-servers"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServers>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/mcp-servers?limit=${MCP_SERVERS_PAGE_SIZE}`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

// One stored server, for its own page. Under the list's key, so every write that
// refreshes the list refreshes this too.
export function useWorkspaceMcpServer(
  workspaceId: string | null,
  serverId: string,
) {
  return useQuery({
    queryKey: [WORKSPACES, workspaceId, "mcp-servers", serverId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServer>(
        workspaceServerPath(workspaceId as string, serverId),
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
}

/**
 * The logo of each of a workspace's servers, by server id: what each one shows
 * and whether it needs a tile. One page at the servers list's own size, so it
 * covers every server that list shows. Under the servers' key, so a write that refreshes
 * the list (a new server, a changed URL) refreshes this too. Reading it makes
 * the gateway fetch nothing; an image URL without a version does, once.
 */
export function useWorkspaceMcpServerLogos(workspaceId: string | null) {
  const query = useQuery({
    queryKey: [WORKSPACES, workspaceId, "mcp-servers", "logos"],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServerLogos>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/mcp-servers/logos?limit=${MCP_SERVERS_PAGE_SIZE}`,
      ),
    enabled: workspaceId !== null,
    staleTime: 60_000,
  })
  return new Map((query.data?.data ?? []).map((logo) => [logo.server_id, logo]))
}

/** An admin's own logo for a server and the tile choice, saved together. */
export function useSetWorkspaceMcpServerLogo() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      serverId,
      tile,
      png,
    }: {
      workspaceId: string
      serverId: string
      tile: WorkspaceMcpServerLogo["logo_tile"]
      /** Absent to keep the logo it has. */
      png?: Blob
    }) => {
      const body = new FormData()
      body.set("tile", tile)
      if (png) body.set("file", png, "logo.png")
      return apiFetch<WorkspaceMcpServerLogo>(
        `${workspaceServerPath(workspaceId, serverId)}/logo`,
        { method: "PUT", body },
      )
    },
    onSuccess: (_logo, { workspaceId }) =>
      queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "mcp-servers", "logos"],
      }),
  })
}

/** Remove an admin's uploaded logo, so the server shows its own again. */
export function useRemoveWorkspaceMcpServerLogo() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      serverId,
    }: {
      workspaceId: string
      serverId: string
    }) =>
      apiFetch<WorkspaceMcpServerLogo>(
        `${workspaceServerPath(workspaceId, serverId)}/logo`,
        { method: "DELETE" },
      ),
    onSuccess: (_logo, { workspaceId }) =>
      queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, "mcp-servers", "logos"],
      }),
  })
}

function workspaceServerPath(workspaceId: string, serverId: string): string {
  return mcpServerPath(workspaceMcpScope(workspaceId), serverId)
}

function mcpAccessKey(workspaceId: string, serverId: string) {
  return [WORKSPACES, workspaceId, "mcp-servers", serverId, "access"] as const
}

// What each key reaches across the workspace's servers. A segment of its own
// beside the server ids, so a grant write can refresh every key's view without
// refetching the servers.
function mcpKeyAccessRoot(workspaceId: string) {
  return [WORKSPACES, workspaceId, "mcp-servers", "keys"] as const
}

// A server's access list: `everyone_tools` and the grants that override it per
// key or per person. Manager-only, so a viewer's 403 is the answer, not a fault.
export function useWorkspaceMcpServerAccess(
  workspaceId: string | null,
  serverId: string,
  enabled = true,
) {
  return useQuery({
    queryKey: mcpAccessKey(workspaceId ?? "", serverId),
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServerAccess>(
        `${workspaceServerPath(workspaceId as string, serverId)}/access`,
      ),
    enabled: enabled && workspaceId !== null,
    staleTime: 30_000,
  })
}

// Whether one key may call one tool, and which rule decides. Read on demand by
// the page's test, so it is keyed on what was asked and never kept fresh.
export function useWorkspaceMcpServerAccessCheck({
  workspaceId,
  serverId,
  apiKeyId,
  tool,
}: {
  workspaceId: string
  serverId: string
  apiKeyId: string
  tool: string
}) {
  return useQuery({
    queryKey: [...mcpAccessKey(workspaceId, serverId), "check", apiKeyId, tool],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServerAccessCheck>(
        `${workspaceServerPath(workspaceId, serverId)}/access/check?api_key_id=${encodeURIComponent(apiKeyId)}&tool=${encodeURIComponent(tool)}`,
      ),
    enabled: apiKeyId !== "" && tool !== "",
    staleTime: 0,
  })
}

// What one key reaches on each of the workspace's servers, for the key editor.
export function useWorkspaceMcpKeyAccess(
  workspaceId: string,
  apiKeyId: string,
  enabled = true,
) {
  return useQuery({
    queryKey: [...mcpKeyAccessRoot(workspaceId), apiKeyId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<WorkspaceMcpServerKeyAccess[]>(
        `/workspaces/${encodeURIComponent(workspaceId)}/mcp-servers/keys/${encodeURIComponent(apiKeyId)}/access`,
      ),
    enabled,
    staleTime: 30_000,
  })
}

// Every grant write answers with the whole access list, so the cache is seeded
// from it rather than refetched. A grant moves what a key reaches and what a
// check answers, so those two are refreshed.
function useGrantWrite<
  Variables extends { workspaceId: string; serverId: string },
>(request: (variables: Variables) => Promise<WorkspaceMcpServerAccess>) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: request,
    onSuccess: (access, { workspaceId, serverId }) => {
      queryClient.setQueryData(mcpAccessKey(workspaceId, serverId), access)
      void queryClient.invalidateQueries({
        queryKey: [...mcpAccessKey(workspaceId, serverId), "check"],
      })
      void queryClient.invalidateQueries({
        queryKey: mcpKeyAccessRoot(workspaceId),
      })
      void queryClient.invalidateQueries({
        queryKey: mcpMyToolsKey(workspaceId, serverId),
      })
    },
  })
}

export function useAddWorkspaceMcpServerGrants() {
  return useGrantWrite(
    ({
      workspaceId,
      serverId,
      body,
    }: {
      workspaceId: string
      serverId: string
      body: CreateWorkspaceMcpServerGrantsRequest
    }) =>
      apiFetch<WorkspaceMcpServerAccess>(
        `${workspaceServerPath(workspaceId, serverId)}/access/grants`,
        { method: "POST", body: JSON.stringify(body) },
      ),
  )
}

export function useUpdateWorkspaceMcpServerGrant() {
  return useGrantWrite(
    ({
      workspaceId,
      serverId,
      grantId,
      tools,
    }: {
      workspaceId: string
      serverId: string
      grantId: string
      tools: string[]
    }) =>
      apiFetch<WorkspaceMcpServerAccess>(
        `${workspaceServerPath(workspaceId, serverId)}/access/grants/${encodeURIComponent(grantId)}`,
        { method: "PATCH", body: JSON.stringify({ tools }) },
      ),
  )
}

export function useDeleteWorkspaceMcpServerGrant() {
  return useGrantWrite(
    ({
      workspaceId,
      serverId,
      grantId,
    }: {
      workspaceId: string
      serverId: string
      grantId: string
    }) =>
      apiFetch<WorkspaceMcpServerAccess>(
        `${workspaceServerPath(workspaceId, serverId)}/access/grants/${encodeURIComponent(grantId)}`,
        { method: "DELETE" },
      ),
  )
}

export function useCreateWorkspaceMcpServer() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      body,
    }: {
      workspaceId: string
      body: CreateWorkspaceMcpServerRequest
    }) =>
      apiFetch<WorkspaceMcpServer>(
        mcpServersPath(workspaceMcpScope(workspaceId)),
        { method: "POST", body: JSON.stringify(body) },
      ),
    onSuccess: (_data, { workspaceId }) => {
      void queryClient.invalidateQueries({
        queryKey: mcpServersKey(workspaceMcpScope(workspaceId)),
      })
      // Storing a server approves the members' requests for it.
      void queryClient.invalidateQueries({
        queryKey: [WORKSPACES, workspaceId, MCP_SERVER_REQUESTS],
      })
      // The catalog leaves out what the workspace has.
      void invalidateWorkspaceMcpCatalog(queryClient, workspaceId)
    },
  })
}

// A partial update, which is what keeps the write-only token's three states
// expressible. See `McpServerSettings` for the rule and how the form maps onto it.
export function useUpdateMcpServer() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
      body,
    }: {
      scope: McpServerScope
      serverId: string
      body: UpdateWorkspaceMcpServerRequest
    }) =>
      apiFetch<WorkspaceMcpServer>(mcpServerPath(scope, serverId), {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: (server, { scope, serverId }) => {
      queryClient.setQueryData(mcpServerKey(scope, serverId), server)
      // The prefix covers the server's access list and every key's view of it,
      // which `everyone_tools` and `enabled` both move.
      invalidateMcpServers(queryClient, scope)
      // A new URL changes which catalog server the workspace has.
      if (scope.kind === "workspace") {
        void invalidateWorkspaceMcpCatalog(queryClient, scope.workspaceId)
      }
    },
  })
}

// Both writes of a workspace's own settings on its organization's server.
const OVERRIDE_WRITE = [WORKSPACES, "mcp-server-override"]

/**
 * Whether a write of the workspace's own settings on this server is in flight,
 * from any control on the page, or the server is being read again. A control
 * waits for both, so it never starts from a row a write has just changed.
 */
export function useWorkspaceMcpServerOverridePending(
  workspaceId: string,
  serverId: string,
): boolean {
  const reading = useIsFetching({
    queryKey: mcpServerKey(workspaceMcpScope(workspaceId), serverId),
    exact: true,
  })
  const writing = useIsMutating({
    mutationKey: OVERRIDE_WRITE,
    predicate: (mutation) => {
      const ids = mutation.state.variables as
        | { workspaceId: string; serverId: string }
        | undefined
      return ids?.workspaceId === workspaceId && ids.serverId === serverId
    },
  })
  return writing + reading > 0
}

/**
 * What a write to a workspace's own settings on its organization's server
 * moves: the server as the workspace reads it (seeded from the answer), every
 * read under the workspace's servers (the list, the access list, each key's
 * view and the caller's tools), and the Playground's tools menu, which offers
 * the server or not.
 */
function useWorkspaceMcpServerOverrideWrite<
  Variables extends { workspaceId: string; serverId: string },
>(request: (variables: Variables) => Promise<WorkspaceMcpServer>) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: OVERRIDE_WRITE,
    mutationFn: request,
    onSuccess: (server, { workspaceId, serverId }) => {
      const scope = workspaceMcpScope(workspaceId)
      queryClient.setQueryData(mcpServerKey(scope, serverId), server)
      void queryClient.invalidateQueries({ queryKey: mcpServersKey(scope) })
      void queryClient.invalidateQueries({
        queryKey: playgroundToolsKey(workspaceId),
      })
    },
    // A write that failed may still have landed (a lost answer, a read after
    // the commit that failed), so the server is read again before another edit.
    onError: (_error, { workspaceId, serverId }) => {
      void queryClient.invalidateQueries({
        queryKey: mcpServerKey(workspaceMcpScope(workspaceId), serverId),
        exact: true,
      })
    },
  })
}

/**
 * Changes a workspace's own settings on its organization's server: its switch,
 * its default access and whether it is attached. Only the fields sent change;
 * null on the default access or the attach setting takes the server's own.
 */
export function useSetWorkspaceMcpServerOverride() {
  return useWorkspaceMcpServerOverrideWrite(
    ({
      workspaceId,
      serverId,
      body,
    }: {
      workspaceId: string
      serverId: string
      body: SetWorkspaceMcpServerOverrideRequest
    }) =>
      apiFetch<WorkspaceMcpServer>(
        `${workspaceServerPath(workspaceId, serverId)}/override`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
  )
}

/** Takes a workspace's own settings off its organization's server, so it follows the server's. */
export function useClearWorkspaceMcpServerOverride() {
  return useWorkspaceMcpServerOverrideWrite(
    ({ workspaceId, serverId }: { workspaceId: string; serverId: string }) =>
      apiFetch<WorkspaceMcpServer>(
        `${workspaceServerPath(workspaceId, serverId)}/override`,
        { method: "DELETE" },
      ),
  )
}

// Connects to a stored server now and records the outcome as its `health`. A
// server that fails answers 200 like one that passes; only a busy gateway (429)
// is an error here.
export function useCheckMcpServer() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
    }: {
      scope: McpServerScope
      serverId: string
    }) =>
      apiFetch<WorkspaceMcpServer>(`${mcpServerPath(scope, serverId)}/check`, {
        method: "POST",
      }),
    onSuccess: (_data, { scope }) => invalidateMcpServers(queryClient, scope),
  })
}

// Checks connection details without storing anything: the dialog's Test
// button. Nothing to invalidate, since nothing was written.
export function useTestMcpServerConnection() {
  return useMutation({
    mutationFn: ({
      scope,
      body,
    }: {
      scope: McpServerScope
      body: CheckWorkspaceMcpServerRequest
    }) =>
      apiFetch<WorkspaceMcpServerHealth>(`${mcpServersPath(scope)}/check`, {
        method: "POST",
        body: JSON.stringify(body),
      }),
  })
}

// A probe answers for the server as it was a moment ago, which is all a
// suggested default needs; re-asking while the review step is open would only
// slow the add down.
const MCP_SERVER_PROBE_STALE_MS = 5 * 60_000

/**
 * A connection check of each of `urls` with no credential, without storing
 * anything: what a server says to a caller who has not signed in. The answer
 * suggests a connection mode, so nothing waits on it and a refusal of the
 * check itself (a busy gateway) is simply no suggestion.
 */
export function useMcpServerProbes(workspaceId: string, urls: string[]) {
  return useQueries({
    queries: urls.map((url) => ({
      queryKey: [WORKSPACES, workspaceId, "mcp-server-probe", url],
      meta: workspaceMeta(workspaceId),
      staleTime: MCP_SERVER_PROBE_STALE_MS,
      retry: false,
      queryFn: () =>
        apiFetch<WorkspaceMcpServerHealth>(
          `${mcpServersPath(workspaceMcpScope(workspaceId))}/check`,
          {
            method: "POST",
            body: JSON.stringify({ url, authorization_token: "" }),
          },
        ),
    })),
  })
}

function mcpConnectionsKey(workspaceId: string) {
  return [WORKSPACES, workspaceId, "mcp-connections"] as const
}

/**
 * Every workspace's answer to which tools its requests may declare. A deployment
 * setting or search tool narrows each of them, whatever the workspace.
 */
function invalidateWorkspaceToolAnswers(queryClient: QueryClient) {
  void queryClient.invalidateQueries({
    predicate: ({ queryKey }) =>
      queryKey[0] === PLAYGROUND && queryKey[2] === "tools",
  })
}

/** The Playground's tools menu says which servers still need a sign-in. */
function playgroundToolsKey(workspaceId: string) {
  return [PLAYGROUND, workspaceId, "tools"] as const
}

// Under the server's key, so a check, an edit, a finished sign-in or a
// connection made through `useCompleteMcpConnection` refreshes it with the server.
function mcpMyToolsKey(workspaceId: string, serverId: string) {
  return [WORKSPACES, workspaceId, "mcp-servers", serverId, "my-tools"] as const
}

/** The caller's own sign-ins to this workspace's per-user servers. */
export function useMyMcpConnections(workspaceId: string | null) {
  return useQuery({
    queryKey: mcpConnectionsKey(workspaceId ?? ""),
    meta: workspaceMeta(workspaceId),
    enabled: workspaceId !== null,
    // Every write that moves it invalidates it, so a minute between reads is safe.
    staleTime: 60_000,
    queryFn: ({ signal }) =>
      apiFetch<McpConnections>(
        `/workspaces/${encodeURIComponent(workspaceId as string)}/mcp-connections`,
        { signal },
      ),
  })
}

/**
 * The tools the caller may use on a server under their own rule. A check, an
 * edit of the server, a rule change, a connection and a disconnection each
 * refresh it.
 */
export function useMyMcpServerTools(
  workspaceId: string | null,
  serverId: string,
  enabled: boolean,
) {
  return useQuery({
    queryKey: mcpMyToolsKey(workspaceId ?? "", serverId),
    meta: workspaceMeta(workspaceId),
    enabled: enabled && workspaceId !== null,
    staleTime: 60_000,
    queryFn: ({ signal }) =>
      apiFetch<WorkspaceMcpServerMyTools>(
        `${workspaceServerPath(workspaceId as string, serverId)}/my-tools`,
        { signal },
      ),
  })
}

/**
 * Starts a manager's sign-in made only to check a Personal server: the answer
 * is where to send the browser. Finishing it records the check and connects
 * nobody.
 */
export function useStartMcpCheckSignIn() {
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
      returnTo,
    }: {
      scope: McpServerScope
      serverId: string
      returnTo: string
    }) =>
      apiFetch<McpConnectionStarted>(
        `${mcpServerPath(scope, serverId)}/check/sign-in`,
        { method: "POST", body: JSON.stringify({ return_to: returnTo }) },
      ),
  })
}

/**
 * Starts a manager's sign-in for everyone on a Shared server: the answer is
 * where to send the browser. Finishing it stores the account as the server's
 * shared account, in place of a token.
 */
export function useStartMcpSharedSignIn() {
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
      returnTo,
    }: {
      scope: McpServerScope
      serverId: string
      returnTo: string
    }) =>
      apiFetch<McpConnectionStarted>(
        `${mcpServerPath(scope, serverId)}/shared-account`,
        { method: "POST", body: JSON.stringify({ return_to: returnTo }) },
      ),
  })
}

/** Ends a Shared server's account. The answer is the server, checked again without it. */
export function useEndMcpSharedAccount() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
    }: {
      scope: McpServerScope
      serverId: string
    }) =>
      apiFetch<WorkspaceMcpServer>(
        `${mcpServerPath(scope, serverId)}/shared-account`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { scope }) => {
      invalidateMcpServers(queryClient, scope)
      if (scope.kind === "workspace") {
        void queryClient.invalidateQueries({
          queryKey: playgroundToolsKey(scope.workspaceId),
        })
      }
    },
  })
}

/**
 * Refreshes what a finished sign-in in another window changed: the caller's
 * connections, the Playground's tools menu, the server's connected users, and,
 * after a check, the server itself. The window that finished it has a query
 * cache of its own, so this page's is refreshed here.
 */
export function useRefreshAfterMcpSignIn() {
  const queryClient = useQueryClient()
  return (scope: McpServerScope, serverId: string) => {
    // The organization's keys hold its servers and their connected users.
    invalidateMcpServers(queryClient, scope)
    if (scope.kind === "organization") return
    for (const queryKey of [
      mcpConnectionsKey(scope.workspaceId),
      playgroundToolsKey(scope.workspaceId),
      mcpServerConnectionsKey(scope, serverId),
    ]) {
      void queryClient.invalidateQueries({ queryKey })
    }
  }
}

/** Starts the caller's sign-in: the answer is where to send the browser. */
export function useStartMcpConnection() {
  return useMutation({
    mutationFn: ({
      workspaceId,
      serverId,
      returnTo,
    }: {
      workspaceId: string
      serverId: string
      returnTo: string
    }) =>
      apiFetch<McpConnectionStarted>(
        `/workspaces/${encodeURIComponent(workspaceId)}/mcp-connections/${encodeURIComponent(serverId)}`,
        { method: "POST", body: JSON.stringify({ return_to: returnTo }) },
      ),
  })
}

/** Finishes a sign-in from the code its authorization server returned. */
export function useCompleteMcpConnection() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      state,
      code,
      iss,
    }: {
      state: string
      code: string
      iss?: string
    }) =>
      apiFetch<McpConnectionCompleted>("/mcp-connections/complete", {
        method: "POST",
        // `JSON.stringify` drops an absent `iss`.
        body: JSON.stringify({ state, code, iss }),
      }),
    onSuccess: (done) => {
      // No workspace is an owner's sign-in to an organization's server.
      const scope =
        done.workspace_id === null
          ? ORGANIZATION_MCP_SCOPE
          : workspaceMcpScope(done.workspace_id)
      // Every finished sign-in lists the server's tools once, so its health moved.
      invalidateMcpServers(queryClient, scope)
      void queryClient.invalidateQueries({
        queryKey: mcpServerConnectionsKey(scope, done.server_id),
      })
      if (done.workspace_id === null) return
      void queryClient.invalidateQueries({
        queryKey: mcpConnectionsKey(done.workspace_id),
      })
      void queryClient.invalidateQueries({
        queryKey: playgroundToolsKey(done.workspace_id),
      })
    },
  })
}

/** Ends the caller's own connection to a server. */
export function useDisconnectMcp() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      serverId,
    }: {
      workspaceId: string
      serverId: string
    }) =>
      apiFetch<void>(
        `/workspaces/${encodeURIComponent(workspaceId)}/mcp-connections/${encodeURIComponent(serverId)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { workspaceId, serverId }) => {
      void queryClient.invalidateQueries({
        queryKey: mcpConnectionsKey(workspaceId),
      })
      void queryClient.invalidateQueries({
        queryKey: playgroundToolsKey(workspaceId),
      })
      void queryClient.invalidateQueries({
        queryKey: mcpServerConnectionsKey(
          workspaceMcpScope(workspaceId),
          serverId,
        ),
      })
      void queryClient.invalidateQueries({
        queryKey: mcpMyToolsKey(workspaceId, serverId),
      })
      // The list's `connected_users`; exact, as the keys under it are handled above.
      void queryClient.invalidateQueries({
        queryKey: mcpServersKey(workspaceMcpScope(workspaceId)),
        exact: true,
      })
    },
  })
}

/** One page of who is connected to a per-user server. Managers of its workspace or organization only. */
export function useMcpServerConnections(
  scope: McpServerScope,
  serverId: string,
  { page, pageSize }: { page: number; pageSize: number },
  enabled: boolean,
) {
  const serverKey = mcpServerConnectionsKey(scope, serverId)
  return useQuery({
    queryKey: [...serverKey, page, pageSize],
    meta: mcpScopeMeta(scope),
    enabled,
    // Other people connect without this page hearing of it, so it is read again sooner.
    staleTime: 30_000,
    // Kept across a page change, never across a change of server.
    placeholderData: (
      previous: McpServerConnections | undefined,
      previousQuery,
    ) =>
      previousQuery !== undefined &&
      serverKey.every((part, index) => previousQuery.queryKey[index] === part)
        ? previous
        : undefined,
    queryFn: ({ signal }) => {
      const params = new URLSearchParams({
        skip: String(page * pageSize),
        limit: String(pageSize),
      })
      return apiFetch<McpServerConnections>(
        `${mcpServerPath(scope, serverId)}/connections?${params}`,
        { signal },
      )
    },
  })
}

/** Ends one user's connection to a server. Managers of its workspace or organization only. */
export function useRemoveMcpServerConnection() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      scope,
      serverId,
      userId,
    }: {
      scope: McpServerScope
      serverId: string
      userId: string
    }) =>
      apiFetch<void>(
        `${mcpServerPath(scope, serverId)}/connections/${encodeURIComponent(userId)}`,
        { method: "DELETE" },
      ),
    onSuccess: (_data, { scope, serverId }) => {
      void queryClient.invalidateQueries({
        queryKey: mcpServerConnectionsKey(scope, serverId),
      })
      // The list's `connected_users`; exact, as the keys under it are handled above.
      void queryClient.invalidateQueries({
        queryKey: mcpServersKey(scope),
        exact: true,
      })
      if (scope.kind === "workspace") {
        void queryClient.invalidateQueries({
          queryKey: mcpConnectionsKey(scope.workspaceId),
        })
        void queryClient.invalidateQueries({
          queryKey: playgroundToolsKey(scope.workspaceId),
        })
      } else {
        // The person stops reaching the server from every workspace.
        invalidateEveryWorkspaceMcpView(queryClient)
      }
    },
  })
}

export function useDeleteWorkspaceMcpServer() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      workspaceId,
      serverId,
    }: {
      workspaceId: string
      serverId: string
    }) =>
      apiFetch<void>(workspaceServerPath(workspaceId, serverId), {
        method: "DELETE",
      }),
    onSuccess: (_data, { workspaceId, serverId }) => {
      // Dropped rather than refetched: the server's own page is still mounted
      // while it navigates away, and a refetch would only earn it a 404.
      const scope = workspaceMcpScope(workspaceId)
      queryClient.removeQueries({ queryKey: mcpServerKey(scope, serverId) })
      void queryClient.invalidateQueries({
        queryKey: mcpServersKey(scope),
        exact: true,
      })
      void queryClient.invalidateQueries({
        queryKey: mcpKeyAccessRoot(workspaceId),
      })
      void invalidateWorkspaceMcpCatalog(queryClient, workspaceId)
    },
  })
}
