import { useQuery } from "@tanstack/react-query"
import type { UsageEntry } from "@/client"
import { useSessionCaller } from "@/shared/api/auth"
import { apiFetch } from "@/shared/api/client"

const OWN_REQUESTS = "starPrompt.ownRequests"

/**
 * The requests attributed to the signed-in person, counted up to `upTo`.
 *
 * The prompt asks only whether there are at least `upTo`, so this reads that many
 * of the caller's newest rows from `/organizations/me/usage`: a list narrowed by
 * `user_id` stops after `upTo` rows on the person's own index, where a count
 * would visit every row they ever sent. The list spans
 * the caller's readable workspaces and is open to every role (an owner or admin
 * reads the whole organization, a member or viewer the workspaces they belong to).
 *
 * Read once at load: the query has no interval and the app does not refetch on
 * focus. Undefined while the read is in flight, after it failed, or while
 * `enabled` is false, which keeps the prompt hidden.
 */
export function useOwnRequestCount(
  enabled: boolean,
  upTo: number,
): number | undefined {
  const caller = useSessionCaller()
  const userId = caller?.user_id
  const query = useQuery({
    queryKey: [OWN_REQUESTS, userId, upTo],
    queryFn: async () => {
      const params = new URLSearchParams({
        user_id: userId as string,
        limit: String(upTo),
      })
      const rows = await apiFetch<UsageEntry[]>(
        `/organizations/me/usage?${params.toString()}`,
      )
      return rows.length
    },
    enabled: enabled && userId !== undefined,
    staleTime: Infinity,
  })
  return query.data
}
