import { useQuery } from "@tanstack/react-query"
import type { UsageCount } from "@/client"
import { useSessionCaller } from "@/shared/api/auth"
import { apiFetch } from "@/shared/api/client"

const OWN_REQUESTS = "starPrompt.ownRequests"

/**
 * The all-time requests attributed to the signed-in person.
 *
 * `/organizations/me/usage/count` is the cheapest read that answers it: the
 * caller's own rows, narrowed by `user_id`, over the caller's readable
 * workspaces, and open to every role (an owner or admin reads the whole
 * organization, a member or viewer the workspaces they belong to). Without a
 * date bound it counts all time.
 *
 * Read once at load: the query has no interval and the app does not refetch on
 * focus. Undefined while the read is in flight, after it failed, or while
 * `enabled` is false, which keeps the prompt hidden.
 */
export function useOwnRequestCount(enabled: boolean): number | undefined {
  const caller = useSessionCaller()
  const userId = caller?.user_id
  const query = useQuery({
    queryKey: [OWN_REQUESTS, userId],
    queryFn: () =>
      apiFetch<UsageCount>(
        `/organizations/me/usage/count?user_id=${encodeURIComponent(userId as string)}`,
      ),
    enabled: enabled && userId !== undefined,
    staleTime: Infinity,
  })
  return query.data?.total
}
