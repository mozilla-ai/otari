import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type {
  CatalogModelDetail,
  CatalogOffering,
  CatalogProviderDetail,
  CatalogProvidersResponse,
  CatalogQueryParams,
  CatalogResponse,
  DiscoverableModelsResponse,
  ModelListResponse,
  ModelMetadataOverride,
  ProviderFilterPreview,
  ProviderFilterPreviewRequest,
} from "@/client"
import { apiFetch } from "@/shared/api/client"
import {
  CATALOG,
  DISCOVERABLE,
  MODELS,
  NO_RETRY,
  workspaceMeta,
} from "@/shared/api/queryKeys"

// The catalog folded by model, priced for the caller. Any session may read it,
// like `/v1/models`; the detail is keyed under the list so a pricing write that
// invalidates CATALOG takes every open detail with it.
// Keyed beside the model id so a detail read and a list read never share a
// cache entry (a model whose id is `list` included), while both still fall
// under the CATALOG prefix invalidations use.
// Existing consumers such as the Playground keep their original bounded read.
// The Models page supplies its filters, skip, and limit explicitly.
export function useCatalog(
  params: CatalogQueryParams = { limit: 1000 },
  enabled = true,
) {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value == null) continue
    for (const entry of Array.isArray(value) ? value : [value]) {
      search.append(key, String(entry))
    }
  }
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "list", params],
    refetchOnWindowFocus: "always",
    meta: workspaceMeta(params.workspace_id),
    queryFn: ({ signal }) =>
      apiFetch<CatalogResponse>(`/catalog/models?${search}`, { signal }),
    staleTime: 60_000,
    // The previous page stands in while a filter or a page changes, never
    // across workspaces: another workspace's list names models this one may
    // not call.
    placeholderData: (previous, previousQuery) =>
      (previousQuery?.queryKey[2] as CatalogQueryParams | undefined)
        ?.workspace_id === params.workspace_id
        ? previous
        : undefined,
    enabled,
  })
}

/**
 * Debounce the term first (`useDebounced`), or the answers race. An empty
 * `workspaceId` is the caller's whole reach; `null` holds the read.
 */
export function useCatalogSearch(
  search: string,
  limit: number,
  enabled = true,
  workspaceId: string | null = "",
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "search", search, limit, workspaceId ?? ""],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<CatalogResponse>(
        `/catalog/models?limit=${limit}${search ? `&search=${encodeURIComponent(search)}` : ""}${workspaceId ? `&workspace_id=${encodeURIComponent(workspaceId)}` : ""}`,
      ),
    staleTime: 60_000,
    // Never across workspaces, for the reason `useCatalog` gives.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[4] === (workspaceId ?? "") ? previous : undefined,
    enabled: enabled && workspaceId !== null,
  })
}

/** One read of what `request`'s filter lists would keep, outside a query. */
export function readProviderFilterPreview(
  request: ProviderFilterPreviewRequest,
  signal?: AbortSignal,
): Promise<ProviderFilterPreview> {
  const timeout = AbortSignal.timeout(15000)
  return apiFetch<ProviderFilterPreview>("/catalog/provider-filters/preview", {
    method: "POST",
    body: JSON.stringify(request),
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  })
}

/**
 * What `request`'s filter lists would keep of the organization's catalog, read
 * with its saved filters lifted, so the answer also lists every provider and
 * maker a list can name. Send all four lists: an omitted one counts as unset,
 * not as the stored one. The previous answer stands in while a new draft is
 * counted. `within` is the organization's lists around a workspace's: the
 * gateway reads its own copy, so here they only date the answer.
 */
export function useProviderFilterPreview(
  request: ProviderFilterPreviewRequest,
  enabled = true,
  within?: object,
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "provider-filters-preview", request, within ?? null],
    queryFn: ({ signal }) => readProviderFilterPreview(request, signal),
    staleTime: 60_000,
    placeholderData: (previous) => previous,
    enabled,
  })
}

/**
 * One model, as the caller may use it. `workspaceId` narrows its offerings to
 * what a request billed to that workspace may call; empty is the caller's whole
 * reach. `enabled` holds the read until the workspace is known. `includeSpeed`
 * also fills how fast each offering answered the organization over 7 days,
 * which a busy organization takes seconds to read, so it is asked for only on
 * demand.
 */
export function useCatalogModel(
  modelId: string | undefined,
  workspaceId = "",
  enabled = true,
  includeSpeed = false,
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "model", modelId, workspaceId, includeSpeed],
    meta: workspaceMeta(workspaceId),
    queryFn: () => {
      const search = new URLSearchParams()
      if (workspaceId) search.set("workspace_id", workspaceId)
      search.set("include_filtered", "true")
      if (includeSpeed) search.set("include_speed", "true")
      const query = search.size > 0 ? `?${search}` : ""
      // Segment by segment: the id carries its vendor, `z-ai/glm-5.3`, and
      // the slash is the path's, not the id's to encode.
      return apiFetch<CatalogModelDetail>(
        `/catalog/models/${(modelId ?? "")
          .split("/")
          .map(encodeURIComponent)
          .join("/")}${query}`,
      )
    },
    staleTime: 60_000,
    // Another tab can change the workspace's filters, which this read carries,
    // and the app turns focus refetches off. The speed read is too slow to
    // repeat on every return to the tab.
    refetchOnWindowFocus: includeSpeed ? false : "always",
    enabled: modelId !== undefined && enabled,
  })
}

/** A page of a catalog list: `skip` and `limit` as the gateway takes them. */
export interface CatalogPage {
  skip: number
  limit: number
}

function catalogPageQuery({ skip, limit }: CatalogPage, workspaceId: string) {
  const search = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  })
  if (workspaceId) search.set("workspace_id", workspaceId)
  return search
}

/**
 * All hosted providers plus other providers with visible models.
 * `workspaceId` limits the models counted for each provider.
 */
export function useCatalogProviders(
  page: CatalogPage,
  workspaceId = "",
  enabled = true,
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "providers", page.skip, page.limit, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: ({ signal }) =>
      apiFetch<CatalogProvidersResponse>(
        `/catalog/providers?${catalogPageQuery(page, workspaceId)}`,
        { signal },
      ),
    staleTime: 60_000,
    // Never across workspaces, for the reason `useCatalog` gives.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[4] === workspaceId ? previous : undefined,
    enabled,
  })
}

/**
 * One provider and a page of the models it offers; 404 for one the caller
 * cannot see. `workspaceId` narrows as `useCatalogProviders` does.
 */
export function useCatalogProvider(
  name: string,
  page: CatalogPage,
  workspaceId = "",
  enabled = true,
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [CATALOG, "provider", name, page.skip, page.limit, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: ({ signal }) =>
      apiFetch<CatalogProviderDetail>(
        `/catalog/providers/${encodeURIComponent(name)}?${catalogPageQuery(page, workspaceId)}`,
        { signal },
      ),
    staleTime: 60_000,
    // Only another page of the same provider stands in.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[2] === name &&
      previousQuery.queryKey[5] === workspaceId
        ? previous
        : undefined,
    enabled,
  })
}

// `enabled` is not the operator composition the reads below use: the catalog is
// readable by any signed-in caller and is already narrowed server-side to what
// that caller could route to. It is for a page with nothing to ask about yet,
// such as an overview before a workspace is selected. `workspaceId` narrows it
// to what a request billed to that workspace may call.
export function useModels(enabled = true, workspaceId = "") {
  return useQuery({
    ...NO_RETRY,
    queryKey: [MODELS, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<ModelListResponse>(
        workspaceId
          ? `/models?workspace_id=${encodeURIComponent(workspaceId)}`
          : "/models",
      ),
    staleTime: 60_000,
    enabled,
  })
}

export function useDiscoverableModels(enabled = true) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [DISCOVERABLE],
    queryFn: () => apiFetch<DiscoverableModelsResponse>("/models/discoverable"),
    staleTime: 5 * 60_000,
    enabled,
  })
}

// Deliberately unscoped, and deliberately without the parameter the endpoint
// would accept: the gateway stores every alias in the default workspace because
// resolution reads a process-wide name-keyed cache, so a filtered list would
// hide live aliases. Leaving the argument here would be a loaded gun beside the
// comment explaining why it must not be fired.
//
// `enabled` is the `useToolSettings` composition: the read is
// deployment-operator-only, so a tenant-facing page declines to ask.

// What a model's server and models.dev do not say, set by whoever holds the
// key that serves it: the operator for the deployment's own providers, an
// organization's owners and admins for its own keys. Saving every field empty
// clears the override. Both the catalog and `/v1/models` read it.
export type ModelOverrideOwner = CatalogOffering["metadata_override_owner"]

const overridePath = (owner: ModelOverrideOwner, selector: string) =>
  `${owner === "organization" ? "/organizations/me" : ""}/model-overrides/${encodeURIComponent(selector)}`

export function useSetModelOverride() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      owner,
      selector,
      body,
    }: {
      owner: ModelOverrideOwner
      selector: string
      body: ModelMetadataOverride
    }) =>
      apiFetch<ModelMetadataOverride>(overridePath(owner, selector), {
        method: "PUT",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
    },
  })
}
