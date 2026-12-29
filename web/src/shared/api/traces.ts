import {
  keepPreviousData,
  type QueryClient,
  replaceEqualDeep,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"
import type {
  TraceActivity,
  TraceActivityTools,
  TraceBreakGlassReadList,
  TraceContentPolicy,
  TraceContentReadList,
  TraceContentShare,
  TraceContentShareCreate,
  TraceContentShareList,
  TraceCount,
  TraceCountsByUser,
  TraceDetail,
  TraceList,
  TraceSeries,
  TraceSortKey,
  TraceSortOrder,
  TraceSummary,
} from "@/client"
import { apiFetch, retryUnlessNotFound } from "@/shared/api/client"
import {
  useDeploymentOperator,
  useOrganizationContext,
} from "@/shared/api/organizations"
import {
  ORGANIZATION_CONTEXT,
  TRACES,
  workspaceMeta,
} from "@/shared/api/queryKeys"
import { mergeActivity } from "@/shared/helpers/mergeActivity"
import type { ChartBucket } from "@/shared/helpers/timeRange"

// What narrows the session list. An empty string is "no filter", the same
// reading the URL state gives a cleared key. `workspaceId` is the shell's
// selected workspace, as the request log takes it; the server only lets it
// narrow the caller's scope, so a workspace outside it reads as empty.
export interface TraceFilters {
  workspaceId: string
  start: string
  // Optional, so a filter that names only a start reads to now.
  end?: string
  q: string
  // Owning users, API keys and models, each matching any of its values. A model
  // matches a session with a call on it.
  userIds?: string[]
  apiKeyIds?: string[]
  models?: string[]
  // "true" keeps sessions with an unrecovered error, "false" those without.
  hasError?: "" | "true" | "false"
}

// An operator reads every workspace on the deployment, anyone else their own
// organization, by the same rule as the usage pages (`useUsageScope`). The
// server derives the scope; this only picks which of the two routes to ask.
function useTraceScope(): { base: string; isReady: boolean } {
  const operator = useDeploymentOperator()
  return {
    base: operator.isOperator ? "/traces" : "/organizations/me/traces",
    isReady: operator.isSettled,
  }
}

// What a deployment with traces off answers, and what is shown until the policy
// loads: no content, so nothing is offered before the deployment says it keeps any.
const NO_CONTENT_POLICY: TraceContentPolicy = {
  content_available: false,
  tool_output: false,
  platform_break_glass: false,
  retention_days: 30,
  session_max_age_days: 90,
}

// What the deployment keeps of agent sessions, and who besides a session's owner
// can open it. Behind a sign-in, not on the public bootstrap; a deployment with
// traces off has no such route, which reads as keeping no content.
export function useTraceContentPolicy(): {
  policy: TraceContentPolicy
  isPending: boolean
} {
  const queryClient = useQueryClient()
  const query = useQuery({
    queryKey: [TRACES, "content-policy"],
    queryFn: () => apiFetch<TraceContentPolicy>("/trace-content/policy"),
    retry: retryUnlessNotFound(queryClient),
    staleTime: 5 * 60 * 1000,
  })
  return { policy: query.data ?? NO_CONTENT_POLICY, isPending: query.isPending }
}

function traceParams(filters: TraceFilters): URLSearchParams {
  const params = new URLSearchParams()
  if (filters.workspaceId) params.set("workspace_id", filters.workspaceId)
  if (filters.start) params.set("start", filters.start)
  if (filters.end) params.set("end", filters.end)
  if (filters.q) params.set("q", filters.q)
  for (const id of filters.userIds ?? []) params.append("user_id", id)
  for (const id of filters.apiKeyIds ?? []) params.append("api_key_id", id)
  for (const model of filters.models ?? []) params.append("model", model)
  if (filters.hasError) params.set("has_error", filters.hasError)
  return params
}

// What the session list is ordered by. The server sorts, so the order holds
// across pages rather than within the one on screen.
export interface TraceSort {
  key: TraceSortKey
  direction: TraceSortOrder
}

export const DEFAULT_TRACE_SORT: TraceSort = {
  key: "last_activity",
  direction: "desc",
}

// One page of sessions, most recently active first unless `sort` says otherwise.
// `keepPreviousData` keeps the current page on screen while the next loads, so
// paging does not flash empty. Like the request log, the list is a snapshot an
// operator reads rather than a feed, so it refetches when asked (a mount, a
// filter, a page) and not on its own.
export function useTraces(
  filters: TraceFilters,
  page: number,
  pageSize: number,
  sort: TraceSort = DEFAULT_TRACE_SORT,
) {
  const scope = useTraceScope()
  return useQuery({
    queryKey: [TRACES, "list", scope.base, filters, page, pageSize, sort],
    meta: workspaceMeta(filters.workspaceId),
    queryFn: () => {
      const params = traceParams(filters)
      params.set("skip", String(page * pageSize))
      params.set("limit", String(pageSize))
      params.set("sort", sort.key)
      params.set("order", sort.direction)
      return apiFetch<TraceList>(`${scope.base}?${params.toString()}`)
    },
    enabled: scope.isReady,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  })
}

export function useTraceCount(filters: TraceFilters, isEnabled = true) {
  const scope = useTraceScope()
  return useQuery({
    queryKey: [TRACES, "count", scope.base, filters],
    meta: workspaceMeta(filters.workspaceId),
    queryFn: () =>
      apiFetch<TraceCount>(
        `${scope.base}/count?${traceParams(filters).toString()}`,
      ),
    enabled: scope.isReady && isEnabled,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  })
}

export function useTraceSeries(filters: TraceFilters, bucket: ChartBucket) {
  const scope = useTraceScope()
  return useQuery({
    queryKey: [TRACES, "series", scope.base, filters, bucket],
    meta: workspaceMeta(filters.workspaceId),
    queryFn: () => {
      const params = traceParams(filters)
      params.set("bucket", bucket)
      return apiFetch<TraceSeries>(`${scope.base}/series?${params.toString()}`)
    },
    enabled: scope.isReady,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  })
}

// One session with its turns and spans. An active session keeps growing, so an
// open one is refetched every few seconds; a settled one is not.
// A trace is keyed by its workspace and its id, so the read names the workspace
// its list entry carried; an empty one is a link from before the URL kept it.
export function useTrace(traceId: string, workspaceId = "") {
  const scope = useTraceScope()
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId }).toString()}`
    : ""
  return useQuery({
    queryKey: [TRACES, "detail", scope.base, traceId, workspaceId],
    meta: workspaceMeta(workspaceId),
    queryFn: () =>
      apiFetch<TraceDetail>(
        `${scope.base}/${encodeURIComponent(traceId)}${query}`,
      ),
    enabled: scope.isReady && traceId !== "",
    staleTime: 5_000,
    // Dropped as soon as nothing renders it, rather than held for the default few
    // minutes: this payload carries the session's prompts, commands and file paths
    // where the reader may open them, and a share the owner ended in between would
    // otherwise be painted from the cache before the refetch answered.
    gcTime: 0,
    refetchInterval: (query) =>
      query.state.data?.state === "active" ? 5_000 : false,
  })
}

// The session a request from the usage log was traced into, by the
// `request_group_id` its rows carry. A request with no trace stored (served
// before traces were on, or expired since) answers 404, which is not retried.
export function useRequestTrace(requestId: string, enabled = true) {
  const scope = useTraceScope()
  return useQuery({
    queryKey: [TRACES, "request", scope.base, requestId],
    queryFn: () =>
      apiFetch<TraceSummary>(
        `${scope.base}/requests/${encodeURIComponent(requestId)}`,
      ),
    enabled: enabled && scope.isReady && requestId !== "",
    staleTime: 60_000,
    retry: retryUnlessNotFound(useQueryClient()),
  })
}

// Sharing one of your own sessions' content. Always on the organization route,
// whichever route reads the session: only its own user shares it, as a member.
const SHARE_BASE = "/organizations/me/traces"

function sharesPath(
  traceId: string,
  workspaceId: string,
  shareId = "",
  page: Record<string, string> = {},
): string {
  const params = new URLSearchParams(page)
  if (workspaceId) params.set("workspace_id", workspaceId)
  const query = params.toString() ? `?${params.toString()}` : ""
  const tail = shareId ? `/${encodeURIComponent(shareId)}` : ""
  return `${SHARE_BASE}/${encodeURIComponent(traceId)}/shares${tail}${query}`
}

function shareReadsPath(
  traceId: string,
  workspaceId: string,
  shareId: string,
  page: Record<string, string>,
): string {
  const params = new URLSearchParams(page)
  if (workspaceId) params.set("workspace_id", workspaceId)
  const share = `${encodeURIComponent(traceId)}/shares/${encodeURIComponent(shareId)}`
  return `${SHARE_BASE}/${share}/reads?${params.toString()}`
}

const SHARES_PAGE = 20

// The shares the session has had, a page at a time, running ones first, with
// the newest reads made through each. Only the session's own user may ask, so
// it is asked only for them.
export function useTraceShares(traceId: string, workspaceId: string) {
  return useInfiniteQuery({
    queryKey: [TRACES, "shares", traceId, workspaceId],
    meta: workspaceMeta(workspaceId),
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      apiFetch<TraceContentShareList>(
        sharesPath(traceId, workspaceId, "", {
          skip: String(pageParam),
          limit: String(SHARES_PAGE),
        }),
      ),
    getNextPageParam: (last, pages) =>
      last.has_more ? pages.length * SHARES_PAGE : undefined,
    enabled: traceId !== "",
    staleTime: 10_000,
  })
}

const SHARE_READS_PAGE = 50

// Every read through one share, a page at a time. A share's own entry carries
// only its newest few, so this is how the owner reaches the rest. Only the
// session's own user may ask, so it is asked only for them.
export function useShareReads(
  traceId: string,
  workspaceId: string,
  shareId: string,
  enabled: boolean,
) {
  return useInfiniteQuery({
    queryKey: [TRACES, "shares", traceId, workspaceId, shareId, "reads"],
    meta: workspaceMeta(workspaceId),
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      apiFetch<TraceContentReadList>(
        shareReadsPath(traceId, workspaceId, shareId, {
          skip: String(pageParam),
          limit: String(SHARE_READS_PAGE),
        }),
      ),
    getNextPageParam: (last, pages) =>
      last.has_more ? pages.length * SHARE_READS_PAGE : undefined,
    enabled: enabled && traceId !== "" && shareId !== "",
    staleTime: 10_000,
  })
}

export function useShareTrace() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      traceId,
      workspaceId,
      body,
    }: {
      traceId: string
      workspaceId: string
      body: TraceContentShareCreate
    }) =>
      apiFetch<TraceContentShare>(sharesPath(traceId, workspaceId), {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [TRACES, "shares"] })
    },
  })
}

export function useEndTraceShare() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      traceId,
      workspaceId,
      shareId,
    }: {
      traceId: string
      workspaceId: string
      shareId: string
    }) =>
      apiFetch<void>(sharesPath(traceId, workspaceId, shareId), {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [TRACES, "shares"] })
    },
  })
}

// Opening a session's content without its owner's share, as an owner of the
// organization. The opening is recorded with its reason before anything opens.
export function useBreakGlass() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      traceId,
      workspaceId,
      reason,
    }: {
      traceId: string
      workspaceId: string
      reason: string
    }) =>
      apiFetch<TraceDetail>(
        `${SHARE_BASE}/${encodeURIComponent(traceId)}/break-glass?${new URLSearchParams({ workspace_id: workspaceId }).toString()}`,
        { method: "POST", body: JSON.stringify({ reason }) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [TRACES, "break-glass"] })
    },
  })
}

const BREAK_GLASS_PAGE = 50

// The organization's owners' break-glass openings, newest first, a page at a
// time, so every opening stays reachable however many follow it. Owners only.
export function useBreakGlassLog() {
  return useInfiniteQuery({
    queryKey: [TRACES, "break-glass"],
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      apiFetch<TraceBreakGlassReadList>(
        `${SHARE_BASE}/audit/break-glass?${new URLSearchParams({
          skip: String(pageParam),
          limit: String(BREAK_GLASS_PAGE),
        }).toString()}`,
      ),
    getNextPageParam: (last, pages) =>
      last.has_more ? pages.length * BREAK_GLASS_PAGE : undefined,
    staleTime: 30_000,
  })
}

/**
 * The organization's sessions surface, whoever asks. The caller-derived
 * `/traces` is the whole deployment for its operator, every tenant's sessions
 * paged through to count one organization's.
 */
const ORGANIZATION_TRACES = "/organizations/me/traces"

/**
 * How many sessions each person has had active at or after `start`, keyed by
 * user id, in one grouped count.
 */
export function useSessionCountsSince(
  start: string,
  workspaceId?: string,
  isEnabled = true,
) {
  return useQuery({
    queryKey: [
      TRACES,
      "counts-since",
      ORGANIZATION_TRACES,
      start,
      workspaceId ?? "",
    ],
    queryFn: async () => {
      const { items } = await apiFetch<TraceCountsByUser>(
        `${ORGANIZATION_TRACES}/count/by-user?${new URLSearchParams({
          start,
          ...(workspaceId ? { workspace_id: workspaceId } : {}),
        })}`,
      )
      return new Map(items.map((item) => [item.user_id, item.count]))
    },
    enabled: isEnabled,
    staleTime: 30_000,
  })
}

/**
 * How many sessions one person has had active at or after `start`: one count,
 * where the list would be read page by page to find it.
 */
export function useSessionCountSince(
  start: string,
  userId: string | null | undefined,
  isEnabled = true,
) {
  return useQuery({
    queryKey: [TRACES, "count-since", ORGANIZATION_TRACES, start, userId ?? ""],
    queryFn: () =>
      apiFetch<TraceCount>(
        `${ORGANIZATION_TRACES}/count?${new URLSearchParams({
          start,
          user_id: userId ?? "",
        })}`,
      ),
    enabled: isEnabled && Boolean(userId),
    staleTime: 30_000,
  })
}

/** As far back as it is read, or as far as the deployment keeps. */
const ACTIVITY_HELD_MS = 90 * 86_400_000
const ACTIVITY_EVERY_MS = 30_000
/** A call is recorded as it ends, so the next read starts a little before the last one did. */
const ACTIVITY_OVERLAP_MS = 120_000
/** Reads everything again this often, for what was recorded late or has expired. */
const ACTIVITY_WHOLE_EVERY_MS = 20 * 60_000

interface HeldActivity {
  activity: TraceActivity
  /** What the last short read brought, to tell when the next brings nothing new. */
  tail: TraceActivity | null
  /** When everything was last read. */
  wholeAt: number
}

/** Another tab can have moved the account to another organization since the page asked. */
function refuseAnotherOrganization(
  client: QueryClient,
  asked: string,
  answered: string | null,
) {
  if (!asked || !answered || answered === asked) return
  void client.invalidateQueries({ queryKey: ORGANIZATION_CONTEXT })
  throw new Error("These sessions are another organization's")
}

/**
 * What one person's agents did in this organization, kept up to date while the
 * page is open. Reads nothing until it knows who.
 */
export function useTraceActivity(userId: string) {
  // One person is the same user in each of their organizations.
  const organization = useOrganizationContext().data?.organization.id ?? ""
  return useQuery({
    queryKey: [TRACES, "activity", organization, userId],
    enabled: userId !== "",
    queryFn: async ({ client, queryKey, signal }): Promise<HeldActivity> => {
      const now = Date.now()
      const held = client.getQueryData<HeldActivity>(queryKey)
      const isWhole = !held || now - held.wholeAt > ACTIVITY_WHOLE_EVERY_MS
      const start = isWhole
        ? now - ACTIVITY_HELD_MS
        : held.activity.end - ACTIVITY_OVERLAP_MS
      const params = traceParams({
        workspaceId: "",
        start: new Date(start).toISOString(),
        q: "",
        userIds: [userId],
      })
      const read = await apiFetch<TraceActivity>(
        `${ORGANIZATION_TRACES}/activity?${params}`,
        { signal },
      )
      refuseAnotherOrganization(client, organization, read.organization_id)
      if (isWhole) return { activity: read, tail: null, wholeAt: now }
      const { tail } = held
      const isSame =
        tail !== null &&
        (["models", "tasks", "sessions", "work"] as const).every(
          (part) => replaceEqualDeep(tail[part], read[part]) === tail[part],
        )
      // The same object back, so nothing on the page renders for it.
      if (isSame) return held
      return {
        activity: mergeActivity(held.activity, read),
        tail: read,
        wholeAt: held.wholeAt,
      }
    },
    select: (held) => held.activity,
    refetchInterval: ACTIVITY_EVERY_MS,
    refetchOnWindowFocus: "always",
    staleTime: ACTIVITY_EVERY_MS,
    // Comparing this much deeply costs more than drawing it.
    structuralSharing: false,
  })
}

const TOOLS_EVERY_MS = 60_000

/** How often one person's sessions in this organization ran each tool, from `start` to `end`. */
export function useTraceActivityTools(
  userId: string,
  start: number,
  end: number,
) {
  const organization = useOrganizationContext().data?.organization.id ?? ""
  return useQuery({
    queryKey: [TRACES, "activity-tools", organization, userId, start, end],
    enabled: userId !== "",
    queryFn: async ({ client, signal }) => {
      const params = traceParams({
        workspaceId: "",
        start: new Date(start).toISOString(),
        end: new Date(end).toISOString(),
        q: "",
        userIds: [userId],
      })
      const read = await apiFetch<TraceActivityTools>(
        `${ORGANIZATION_TRACES}/activity/tools?${params}`,
        { signal },
      )
      refuseAnotherOrganization(client, organization, read.organization_id)
      return read
    },
    placeholderData: keepPreviousData,
    refetchInterval: TOOLS_EVERY_MS,
    staleTime: TOOLS_EVERY_MS,
  })
}
