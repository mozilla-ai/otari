import {
  useInfiniteQuery,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"

import type { OrganizationContext, ReceiptDetail, ReceiptList } from "@/client"
import { apiFetch } from "@/shared/api/client"
import { useOrganizationContext } from "@/shared/api/organizations"
import { ORGANIZATION_CONTEXT, RECEIPTS } from "@/shared/api/queryKeys"

// What each Git branch cost (`/organizations/me/receipts`). The server derives
// the scope from the caller's membership, as it does for usage. The previous
// answer stays on screen while a new period or scope loads, and
// `isPlaceholderData` says so: the caller marks it as not yet the answer. The
// active organization is in every key, and rows are never kept across a switch
// of it, as `useAllSpendCeilings` does.

const RECEIPTS_PAGE = 100

export interface ReceiptFilters {
  start_date: string
  end_date?: string
  /** Narrows to one person's sessions. */
  user_id?: string
  /** Narrows to one workspace of the caller's scope. */
  workspace_id?: string
}

function paramsOf(filters: ReceiptFilters): URLSearchParams {
  const params = new URLSearchParams({ start_date: filters.start_date })
  if (filters.end_date) params.set("end_date", filters.end_date)
  if (filters.user_id) params.set("user_id", filters.user_id)
  if (filters.workspace_id) params.set("workspace_id", filters.workspace_id)
  return params
}

/** The window's branches, dearest first, a page at a time. */
export function useReceipts(filters: ReceiptFilters, enabled = true) {
  const queryClient = useQueryClient()
  const context = useOrganizationContext().data
  const organizationId = context?.organization?.id
  return useInfiniteQuery({
    queryKey: [RECEIPTS, organizationId ?? null, filters],
    initialPageParam: 0,
    queryFn: ({ pageParam }) => {
      const params = paramsOf(filters)
      params.set("skip", String(pageParam))
      params.set("limit", String(RECEIPTS_PAGE))
      return apiFetch<ReceiptList>(
        `/organizations/me/receipts?${params.toString()}`,
      )
    },
    getNextPageParam: (last, pages) =>
      last.has_more ? pages.length * RECEIPTS_PAGE : undefined,
    enabled: () =>
      enabled &&
      organizationId !== undefined &&
      queryClient.getQueryData<OrganizationContext>(ORGANIZATION_CONTEXT) ===
        context,
    staleTime: 30_000,
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === (organizationId ?? null)
        ? previous
        : undefined,
  })
}

export interface ReceiptTask {
  repo: string
  branch: string
}

export function useReceiptDetail(task: ReceiptTask, filters: ReceiptFilters) {
  const queryClient = useQueryClient()
  const context = useOrganizationContext().data
  const organizationId = context?.organization?.id
  return useQuery({
    queryKey: [RECEIPTS, organizationId ?? null, "detail", task, filters],
    queryFn: () => {
      const params = paramsOf(filters)
      params.set("repo", task.repo)
      params.set("branch", task.branch)
      return apiFetch<ReceiptDetail>(
        `/organizations/me/receipts/detail?${params.toString()}`,
      )
    },
    enabled: () =>
      organizationId !== undefined &&
      queryClient.getQueryData<OrganizationContext>(ORGANIZATION_CONTEXT) ===
        context,
    staleTime: 30_000,
    // The same branch of the same organization under another period or scope;
    // never another branch's.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === (organizationId ?? null) &&
      JSON.stringify(previousQuery?.queryKey[3]) === JSON.stringify(task)
        ? previous
        : undefined,
  })
}
