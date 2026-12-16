import { useState } from "react"
import { useIsOrganizationManager } from "@/features/organization/access"
import { attributionId } from "@/features/organization/attribution"
import {
  canManageWorkspace,
  isManagementRole,
  memberRowKey,
} from "@/features/organization/roles"
import { type PersonRow, personRows } from "@/features/people/people"
import { type SpendWindow, windowOf } from "@/features/spend/period"
import { readState, type Spend, useSpend } from "@/features/spend/useSpend"
import { useKeys, useKeysScope } from "@/shared/api/apiKeys"
import {
  useOrganizationContext,
  useOrganizationMembers,
} from "@/shared/api/organizations"
import {
  useSessionCountSince,
  useSessionCountsSince,
} from "@/shared/api/traces"
import { useRefusalsSince } from "@/shared/api/usage"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"

/**
 * "This month" on People, as Home reads it: the calendar month so far, over
 * one clock for the page's life so the queries keyed on it hold still.
 */
export function useMonth(): { window: SpendWindow; now: number } {
  const [now] = useState(() => Date.now())
  return { window: windowOf("month", now), now }
}

interface People {
  rows: PersonRow[]
  /**
   * Every spend ceiling, with ended periods read as nothing spent, for a
   * manager; undefined for anyone the read refuses.
   */
  ceilings: Spend["ceilings"] | undefined
  /**
   * The workspace every per-person figure is read for: the rail's selected one
   * on the list, or undefined for the whole organization.
   */
  workspaceId: string | undefined
  isLoading: boolean
  error: unknown
}

/**
 * The roster for a month. `inSelectedWorkspace` lists only the people of the
 * workspace the rail has selected, and reads every figure for it (the whole
 * organization for a caller with none selected). Without it, everyone is
 * listed and every figure is the caller's whole view across workspaces, so a
 * person's own page opens for someone outside the selected workspace and
 * shows what they did there. `personId` is a person's page: only that
 * person's sessions are counted, in one read.
 */
export function usePeople(
  window: SpendWindow,
  now: number,
  {
    inSelectedWorkspace = false,
    personId,
  }: { inSelectedWorkspace?: boolean; personId?: string } = {},
): People {
  const { selected, isSettled } = useSelectedWorkspace()
  const isManager = useIsOrganizationManager()
  const contextRead = useOrganizationContext()
  const context = contextRead.data
  const members = useOrganizationMembers()
  const personUserId = personId
    ? (members.data ?? [])
        .filter((member) => memberRowKey(member) === personId)
        .map(attributionId)
        .find((id) => id !== null)
    : undefined
  // The list reads Home's query, so a person's spend and tokens here are what
  // Home's People cut says. No "vs previous" on People or a person's page, so
  // no previous window. On the list every figure is the selected workspace's,
  // as the roster is; with none selected, and on a person's page, it is every
  // workspace the caller reads. A person's page reads only that person's rows,
  // once the roster has said who they are recorded as, and nothing for someone
  // recorded as no one. A roster that failed to load settles the page too, so
  // its error shows rather than a spinner.
  const isReady =
    (!inSelectedWorkspace || isSettled) &&
    (personId === undefined || members.data !== undefined || members.isError)
  const canReadUsage =
    isReady && (personId === undefined || personUserId !== undefined)
  // A deployment that records no sessions serves no route to read them from.
  const hasSessions = useSurfaces()("traces")
  const workspaceId = inSelectedWorkspace ? selected?.workspace_id : undefined
  const spend = useSpend(window, {
    workspaceId,
    userId: personUserId,
    isEnabled: canReadUsage,
    resetEndedAt: now,
    withPrevious: false,
  })
  const keysScope = useKeysScope()
  // `useSpend` reads the key list too; this is the same query, asked once.
  const keys = useKeys()
  const refusals = useRefusalsSince(
    window.start,
    workspaceId,
    canReadUsage,
    personUserId,
  )
  const sessions = useSessionCountsSince(
    window.start,
    workspaceId,
    isReady && hasSessions && personId === undefined,
  )
  const personSessions = useSessionCountSince(
    window.start,
    personUserId,
    isReady && hasSessions && personId !== undefined,
  )
  const sessionRead = personId === undefined ? sessions : personSessions
  const ownMembership = context?.organization_member_id
  // The server counts other people's sessions only in the workspaces the caller
  // manages, so anywhere else a missing count is not a zero. A person's page
  // reads every workspace the caller shares with them, and the count is whole
  // only when the caller manages each one. An organization owner or admin is in
  // all of them.
  const person = personId
    ? (members.data ?? []).find((member) => memberRowKey(member) === personId)
    : undefined
  const theirs =
    person && !(person.status === "active" && isManagementRole(person.role))
      ? new Set((person.workspaces ?? []).map((one) => one.workspace_id))
      : undefined
  const read = (context?.workspace_memberships ?? []).filter((one) =>
    workspaceId !== undefined
      ? one.workspace_id === workspaceId
      : (theirs?.has(one.workspace_id) ?? true),
  )
  const countsEveryone =
    read.length > 0 &&
    read.every((one) => canManageWorkspace(context, one.role))
  return {
    rows: personRows(members.data ?? [], {
      spendRows: spend.people,
      refusalsByUser: refusals.data?.by_user ?? [],
      sessionCounts:
        personId === undefined
          ? sessions.data
          : personUserId && personSessions.data
            ? new Map([[personUserId, personSessions.data.count]])
            : undefined,
      unread: {
        spend: spend.reads.usage === "failed",
        sessions: readState(sessionRead) === "failed",
        refusals: readState(refusals) === "failed",
        keys: readState(keys) === "failed",
      },
      sessionReaderMemberIds:
        isManager || countsEveryone
          ? undefined
          : new Set(ownMembership ? [ownMembership] : []),
      keys: keys.data ?? [],
      now,
      rosterReadAt: members.dataUpdatedAt || now,
      keyReaderMemberIds: keysScope.isDeploymentWide
        ? undefined
        : new Set(ownMembership ? [ownMembership] : []),
      workspaceId: inSelectedWorkspace ? selected?.workspace_id : undefined,
      visibleWorkspaceIds: isManager
        ? undefined
        : new Set(
            (context?.workspace_memberships ?? []).map(
              (one) => one.workspace_id,
            ),
          ),
    }),
    ceilings: isManager ? spend.ceilings : undefined,
    workspaceId,
    isLoading:
      !isReady ||
      spend.isLoading ||
      keys.isLoading ||
      refusals.isLoading ||
      sessionRead.isLoading,
    error:
      spend.error ??
      members.error ??
      keys.error ??
      refusals.error ??
      sessionRead.error ??
      contextRead.error,
  }
}
