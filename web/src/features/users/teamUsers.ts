import { useMemo, useState } from "react"

import type { OrganizationMembers } from "@/client"
import { useSessionCaller } from "@/shared/api/auth"
import { useOrganizationMembersPage } from "@/shared/api/organizations"

/**
 * Rows the roster probe asks for. Pending invitations are listed with the
 * active members, so a probe of two would call a person with two invitations
 * out a team; ten leaves that to an organization this size or larger.
 */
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
 * Reads one page of the roster. It counts the organization's active members,
 * not the workspace's, which the roster does not carry. A page that cannot
 * rule a team out, because more members are listed than it holds and fewer
 * than two of its own are active, counts as a team. An unreadable roster counts
 * as a team.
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

/**
 * Whether the dashboard should draw per-user columns, user filters and a
 * "by user" cut. A person alone in their workspace has one answer to "who",
 * so these appear once a second member exists. A caller waits on this only to
 * place the user surface itself, never to draw the page.
 */
export function useTeamUsers(): TeamUsers {
  const probe = useOrganizationMembersPage(0, PROBE_SIZE)
  const caller = useSessionCaller()
  // A rejected read is final: 401 and 403 are not retried, and anything else
  // has used its retries. A refetch over a past failure reads as pending again,
  // so the error count, not the status, says it failed.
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
 * a loaded row belongs to someone other than the viewer, and then stays for as
 * long as the table is mounted, so paging and live refreshes do not make it
 * come and go.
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
