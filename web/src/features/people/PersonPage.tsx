import { Link, useNavigate } from "@tanstack/react-router"
import { Button } from "@/design-system/actions/Button"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { KpiCell } from "@/design-system/metrics/KpiCell"
import { KpiStrip } from "@/design-system/metrics/KpiStrip"
import { MemberAvatar } from "@/features/account/avatar/MemberAvatar"
import { useIsOrganizationManager } from "@/features/organization/access"
import {
  canManageWorkspace,
  membershipLabel,
} from "@/features/organization/roles"
import { orgViewerLimit, workspaceRoleOf } from "@/features/people/addPeople"
import { ChangeWorkspaceRoleDialog } from "@/features/people/ChangeWorkspaceRoleDialog"
import { InvitationChip } from "@/features/people/InvitationChip"
import { PersonBudget } from "@/features/people/PersonBudget"
import { PersonModels } from "@/features/people/PersonModels"
import { PersonSessions } from "@/features/people/PersonSessions"
import { activeKeysOf } from "@/features/people/people"
import { personActions } from "@/features/people/personActions"
import { RemovePersonDialog } from "@/features/people/RemovePersonDialog"
import { useMonth, usePeople } from "@/features/people/usePeople"
import { useWorkspaceAction } from "@/features/people/useWorkspaceAction"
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

/**
 * One person: their month as Home reads it (spend, tokens, sessions,
 * refusals) with their API keys beside it, the spend rule that applies to
 * them, the models the month went to, and their sessions. A deployment that
 * records no sessions shows none of them.
 */
export function PersonPage({ personId }: { personId: string }) {
  const navigate = useNavigate()
  const hasSessions = useSurfaces()("traces")
  const { window, now } = useMonth()
  const people = usePeople(window, now, { personId })
  const context = useOrganizationContext().data
  const { selected } = useSelectedWorkspace()
  const canManageOrganization = useIsOrganizationManager()
  // The list `usePeople` counts from, for when a key was last used.
  const keys = useKeys()
  const [isRemoveOpen, openRemove, closeRemove] = useWorkspaceAction<true>(
    selected?.workspace_id,
  )
  const [isRoleOpen, openRole, closeRole] = useWorkspaceAction<true>(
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
    canManageOrganization,
  })
  const workspaceRole = selected
    ? workspaceRoleOf(person.member, selected.workspace_id)
    : undefined
  const viewerLimit = person.isInvited
    ? undefined
    : orgViewerLimit(person.role, workspaceRole)
  // Usage and sessions reach a member or viewer for their own workspaces only.
  const hidden = person.isOutsideView ? "—" : undefined
  const hiddenWhy = person.isOutsideView ? "Not in your workspaces" : undefined
  const teams = person.teams.length > 0 ? person.teams.join(", ") : undefined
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
              {actions.changeRole ? (
                <Button onPress={() => openRole(true)}>
                  Change workspace role
                </Button>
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
              selected && workspaceRole
                ? `${membershipLabel(workspaceRole)} in ${selected.name}`
                : "",
              teams
                ? `${teams} ${person.teams.length > 1 ? "workspaces" : "workspace"}`
                : "",
              person.email,
            ]
              .filter(Boolean)
              .join(" · ")}
            {person.isInvited ? (
              <InvitationChip isExpired={person.isInvitationExpired} />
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
            ? hasSessions
              ? "Their models and sessions are in workspaces you are not in."
              : "Their models are in workspaces you are not in."
            : hasSessions
              ? "No sessions yet."
              : "No requests yet."}
        </p>
      )}

      {isRoleOpen && selected && person.member.user_id ? (
        <ChangeWorkspaceRoleDialog
          name={person.name}
          userId={person.member.user_id}
          currentRole={workspaceRole ?? "member"}
          workspaceId={selected.workspace_id}
          workspaceName={selected.name}
          onClose={closeRole}
        />
      ) : null}
      {selected ? (
        <RemovePersonDialog
          person={person}
          workspaceId={selected.workspace_id}
          workspaceName={selected.name}
          isOpen={isRemoveOpen === true}
          onOpenChange={(open) => {
            if (!open) closeRemove()
          }}
          // An invitation revoked leaves nobody at this link.
          onDone={
            person.isInvited
              ? () => void navigate({ to: "/people" })
              : undefined
          }
        />
      ) : null}
    </>
  )
}
