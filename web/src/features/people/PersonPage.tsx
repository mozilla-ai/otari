import { Link, useNavigate } from "@tanstack/react-router"
import { Button } from "@/design-system/actions/Button"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { KpiCell } from "@/design-system/metrics/KpiCell"
import { KpiStrip } from "@/design-system/metrics/KpiStrip"
import { MemberAvatar } from "@/features/account/avatar/MemberAvatar"
import {
  canManageWorkspace,
  isManagementRole,
  membershipLabel,
} from "@/features/organization/roles"
import {
  INHERITED_ACCESS,
  isInheritedMember,
  organizationManagerLabel,
  orgRoleNote,
  workspaceRoleOf,
} from "@/features/people/addPeople"
import { InvitationChip } from "@/features/people/InvitationChip"
import { PersonBudget } from "@/features/people/PersonBudget"
import { PersonModels } from "@/features/people/PersonModels"
import { PersonSessions } from "@/features/people/PersonSessions"
import { activeKeysOf } from "@/features/people/people"
import { personActions } from "@/features/people/personActions"
import { RemovePersonDialog } from "@/features/people/RemovePersonDialog"
import { useMonth, usePeople } from "@/features/people/usePeople"
import { useWorkspaceAction } from "@/features/people/useWorkspaceAction"
import { WorkspaceRoleSelect } from "@/features/people/WorkspaceRoleSelect"
import { useKeys } from "@/shared/api/apiKeys"
import { useOrganizationContext } from "@/shared/api/organizations"
import { BackLink } from "@/shared/components/BackLink"
import {
  formatNumber,
  formatRelative,
  formatTokens,
  formatUsd,
} from "@/shared/helpers/format"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"
import { useToast } from "@/shared/hooks/useToast"

/**
 * One person: their month as Home reads it (spend, tokens, sessions,
 * refusals) with their API keys beside it, the spend rule that applies to
 * them, the models the month went to, and their sessions. A deployment that
 * records no sessions shows none of them.
 */
export function PersonPage({ personId }: { personId: string }) {
  const navigate = useNavigate()
  const toast = useToast()
  const hasSessions = useSurfaces()("traces")
  const { window, now } = useMonth()
  const people = usePeople(window, now, { personId })
  const context = useOrganizationContext().data
  const { selected } = useSelectedWorkspace()
  // The list `usePeople` counts from, for when a key was last used.
  const keys = useKeys()
  const [isRemoveOpen, openRemove, closeRemove] = useWorkspaceAction<true>(
    selected?.workspace_id,
  )
  const person = people.rows.find((row) => row.id === personId)

  if (people.isLoading) return <PageLoading />
  if (!person) {
    return people.error ? (
      <>
        <BackLink to="/people" label="People" />
        <ErrorBanner error={people.error} />
      </>
    ) : (
      <>
        <BackLink to="/people" label="People" />
        <EmptyState
          title="No person at this link"
          description="They may have been removed from the organization."
        />
      </>
    )
  }

  // The row actions of the workspace selected in the rail, as People offers them.
  const actions = personActions({
    member: person.member,
    workspaceId: selected?.workspace_id,
    canManageWorkspace: canManageWorkspace(context, selected?.role),
    callerOrgRole: context?.role,
    callerMemberId: context?.organization_member_id,
  })
  const workspaceRole = selected
    ? workspaceRoleOf(person.member, selected.workspace_id)
    : undefined
  const viewerLimit = person.isInvited
    ? undefined
    : orgRoleNote(person.role, workspaceRole)
  const managedUsageOnly =
    !person.isOutsideView &&
    !person.isInvited &&
    !isManagementRole(context?.role) &&
    person.member.organization_member_id !== context?.organization_member_id
  const hidden = person.isOutsideView ? "—" : undefined
  const hiddenWhy = person.isOutsideView ? "Private" : undefined
  const teams =
    !person.isInvited && isManagementRole(person.role)
      ? "Every workspace"
      : person.teams.length > 0
        ? `${person.teams.join(", ")} ${person.teams.length > 1 ? "workspaces" : "workspace"}`
        : ""
  const lastUsed = activeKeysOf(keys.data ?? [], person.member, now)
    .map((key) => key.last_used_at)
    .filter((at): at is string => typeof at === "string")
    .sort()
    .at(-1)

  return (
    <>
      <BackLink to="/people" label="People" />
      <PageIntro
        title={person.name}
        action={
          actions.changeRole || actions.remove || actions.revoke ? (
            <span className="flex flex-wrap gap-2">
              {actions.changeRole && selected && person.member.user_id ? (
                <WorkspaceRoleSelect
                  key={person.member.user_id}
                  label={`Role in ${selected.name}`}
                  name={person.name}
                  userId={person.member.user_id}
                  orgRole={person.role}
                  currentRole={workspaceRole ?? "member"}
                  workspaceId={selected.workspace_id}
                  workspaceName={selected.name}
                />
              ) : null}
              {actions.remove ? (
                <Button variant="danger" onPress={() => openRemove(true)}>
                  Remove from workspace
                </Button>
              ) : null}
              {actions.revoke ? (
                <Button variant="danger" onPress={() => openRemove(true)}>
                  Revoke invitation
                </Button>
              ) : null}
            </span>
          ) : undefined
        }
        detail={
          <span className="inline-flex flex-wrap items-center gap-2">
            <MemberAvatar
              userId={person.member.user_id}
              face={person.member.avatar_face}
            />
            {[
              organizationManagerLabel(person.role) ??
                (selected && workspaceRole
                  ? `${membershipLabel(workspaceRole)} in ${selected.name}`
                  : ""),
              teams,
              person.email,
            ]
              .filter(Boolean)
              .join(" · ")}
            {person.isInvited ? (
              <InvitationChip isExpired={person.isInvitationExpired} />
            ) : null}
            {selected &&
            isInheritedMember(person.member, selected.workspace_id) ? (
              <span className="basis-full text-caption">
                {INHERITED_ACCESS} in {selected.name}
              </span>
            ) : null}
            {viewerLimit ? (
              <span className="basis-full text-caption">
                {viewerLimit.sentence}
              </span>
            ) : null}
          </span>
        }
      />
      <ErrorBanner error={people.error} />

      {managedUsageOnly ? (
        <p className="text-body text-muted">
          Usage includes only the workspaces you manage.
        </p>
      ) : null}
      <KpiStrip isEmpty={false} columns={hasSessions ? 5 : 4}>
        <KpiCell
          label="Spent this month"
          value={
            hidden ?? (person.unread.spend ? "—" : formatUsd(person.spend))
          }
          subline={hiddenWhy ?? window.label}
        />
        <KpiCell
          label="Tokens this month"
          value={
            hidden ?? (person.unread.spend ? "—" : formatTokens(person.tokens))
          }
          subline={
            hiddenWhy ??
            (person.unread.spend
              ? window.label
              : `${formatNumber(person.spendRow?.requests ?? 0)} requests`)
          }
        />
        {hasSessions ? (
          <KpiCell
            label="Sessions this month"
            value={
              hidden ??
              (person.unread.sessions ? "—" : formatNumber(person.sessions))
            }
            subline={hiddenWhy ?? window.label}
          />
        ) : null}
        <KpiCell
          label="Refused requests"
          value={
            hidden ??
            (person.unread.refusals ? "—" : formatNumber(person.refusals))
          }
          severity={
            person.refusals > 0 && !person.unread.refusals
              ? { status: "warn", word: "Review" }
              : undefined
          }
          subline={hiddenWhy ?? "This month"}
        />
        <KpiCell
          label="Active API keys"
          value={
            person.unread.keys || person.apiKeys === undefined
              ? "—"
              : formatNumber(person.apiKeys)
          }
          subline={
            person.unread.keys
              ? window.label
              : person.apiKeys === undefined
                ? "Not shown to you"
                : person.apiKeys === 0
                  ? "None active"
                  : lastUsed
                    ? `Used ${formatRelative(lastUsed)}`
                    : "Never used"
          }
          // On the line under the figure rather than as a graphic: no other
          // cell here has one, and one cell with a graphic row drops its
          // neighbors' figures off its baseline.
          delta={
            person.apiKeys && person.userId ? (
              <Link
                to="/keys"
                search={{ owner: person.userId }}
                className="shrink-0 text-link underline max-sm:inline-flex max-sm:min-h-11 max-sm:items-center"
              >
                See their API keys
              </Link>
            ) : undefined
          }
        />
      </KpiStrip>

      <PersonBudget
        person={person}
        ceilings={people.ceilings}
        isReadFailed={Boolean(people.error)}
      />

      {person.userId && !person.isOutsideView ? (
        <>
          <PersonModels userId={person.userId} window={window} />
          {hasSessions ? (
            <PersonSessions
              person={person}
              userId={person.userId}
              window={window}
            />
          ) : null}
        </>
      ) : (
        <p className="text-body text-muted">
          {person.isOutsideView
            ? "You can only see another person’s usage in workspaces you manage."
            : hasSessions
              ? "No sessions yet."
              : "No requests yet."}
        </p>
      )}

      {selected && isRemoveOpen ? (
        <RemovePersonDialog
          person={person}
          workspaceId={selected.workspace_id}
          workspaceName={selected.name}
          isOpen
          onOpenChange={(open) => {
            if (!open) closeRemove()
          }}
          // An invitation revoked leaves nobody at this link.
          onDone={
            person.isInvited
              ? () => {
                  void navigate({ to: "/people" })
                  toast.show({
                    title: "Invitation revoked",
                    description: person.name,
                  })
                }
              : undefined
          }
        />
      ) : null}
    </>
  )
}
