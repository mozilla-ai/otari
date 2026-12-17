import { useMemo, useState } from "react"

import type { OrganizationMembers } from "@/client"
import { useSessionCaller } from "@/shared/api/auth"
import { useOrganizationMembersPage } from "@/shared/api/organizations"

/** Pending invitations are listed with active members, so a probe of two could mistake invitations for a team. */
const PROBE_SIZE = 10

export interface TeamUsers {
  /** False until the probe has answered or failed. */
  isResolved: boolean
  /**
   * Whether anything that tells users apart is worth drawing: two or more
   * active members, or a roster that could not be read.
   */
  isTeam: boolean
  /** Whether any of these ids belongs to someone other than the signed-in person. */
  hasOthers: (userIds: Iterable<string | null | undefined>) => boolean
}

/**
 * Counts the organization's active members from one roster page. A page that
 * cannot rule a team out, or an unreadable roster, counts as a team.
 */
export function teamUsers(
  probe: OrganizationMembers | undefined,
  isFailed: boolean,
  viewerId?: string,
): TeamUsers {
  const listed = probe?.data ?? []
  const active = listed.filter((member) => member.status === "active").length
  const isUnseen = probe !== undefined && probe.count > listed.length
  return {
    isResolved: probe !== undefined || isFailed,
    isTeam: isFailed || active > 1 || isUnseen,
    hasOthers: (userIds) => {
      if (!viewerId) return false
      for (const id of userIds) if (id && id !== viewerId) return true
      return false
    },
  }
}

/** Whether the dashboard should draw per-user columns, filters and cuts. */
export function useTeamUsers(): TeamUsers {
  const probe = useOrganizationMembersPage(0, PROBE_SIZE)
  const caller = useSessionCaller()
  // A refetch over a final failure reads as pending again, so the error count
  // says it failed.
  const isFailed =
    probe.data === undefined && (probe.isError || probe.errorUpdateCount > 0)
  const viewerId = caller?.user_id
  return useMemo(
    () => teamUsers(probe.data, isFailed, viewerId),
    [probe.data, isFailed, viewerId],
  )
}

/**
 * Whether a table draws its User column. Alone on the roster, it appears once
 * a loaded row belongs to someone other than the viewer, and then stays while
 * the table pages or refreshes within the same `scope`. A new scope starts
 * over, and rows kept on screen from the previous query (`isPlaceholder`) do
 * not count.
 */
export function useShowUserColumn(
  userIds: Iterable<string | null | undefined>,
  { scope, isPlaceholder }: { scope: string; isPlaceholder: boolean },
): boolean {
  const team = useTeamUsers()
  const [seenIn, setSeenIn] = useState<string>()
  const hasOthers = !isPlaceholder && team.hasOthers(userIds)
  if (hasOthers && seenIn !== scope) setSeenIn(scope)
  return team.isTeam || hasOthers || seenIn === scope
}
