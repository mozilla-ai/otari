import { useMemo, useState } from "react"

import type { OrganizationMember } from "@/client"
import { useOrganizationMembers } from "@/shared/api/organizations"

export interface TeamUsers {
  /** False until the roster has answered or failed. */
  isResolved: boolean
  /**
   * Whether anything that tells users apart is worth drawing: two or more
   * active members, or a roster that could not be read.
   */
  isTeam: boolean
  /**
   * Whether any of these ids belongs to someone other than the workspace's
   * members, such as a member who has since been removed.
   */
  hasOthers: (userIds: Iterable<string | null | undefined>) => boolean
}

/**
 * Reads the roster the page already holds. An unreadable roster counts as a
 * team, which keeps the user surfaces a page showed before this rule.
 */
export function teamUsers(
  members: readonly OrganizationMember[] | undefined,
  isFailed: boolean,
): TeamUsers {
  const active = (members ?? []).filter((member) => member.status === "active")
  const ids = new Set(
    active.flatMap((member) =>
      [member.user_id, member.attribution_user_id].filter((id): id is string =>
        Boolean(id),
      ),
    ),
  )
  return {
    isResolved: members !== undefined || isFailed,
    isTeam: isFailed || active.length > 1,
    hasOthers: (userIds) => {
      for (const id of userIds) if (id && !ids.has(id)) return true
      return false
    },
  }
}

/**
 * Whether the dashboard should draw per-user columns, user filters and a
 * "by user" cut. A person alone in their workspace has one answer to "who",
 * so these appear once a second member exists. A failed read settles from its
 * first failure, so a page waiting on it is not held for the query's retries.
 */
export function useTeamUsers(): TeamUsers {
  const members = useOrganizationMembers()
  // A failed query refetches when a page mounts over it and reads as pending
  // again, so a failure is counted from the cache, not from the status.
  const isFailed =
    members.data === undefined &&
    (members.errorUpdateCount > 0 || members.failureCount > 0)
  return useMemo(
    () => teamUsers(members.data, isFailed),
    [members.data, isFailed],
  )
}

/**
 * Whether a table draws its User column. Alone on the roster, it appears once
 * a row belongs to someone who is not a member, and then stays for as long as
 * the table is mounted, so paging and live refreshes do not make it come and go.
 */
export function useShowUserColumn(
  userIds: Iterable<string | null | undefined>,
): boolean {
  const team = useTeamUsers()
  const [hasSeenOthers, setHasSeenOthers] = useState(false)
  const hasOthers = team.hasOthers(userIds)
  if (hasOthers && !hasSeenOthers) setHasSeenOthers(true)
  return team.isTeam || hasOthers || hasSeenOthers
}
