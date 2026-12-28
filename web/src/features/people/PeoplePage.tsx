import { Link, useNavigate } from "@tanstack/react-router"
import { useState } from "react"
import { FiUserMinus, FiUserPlus } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import {
  RowMenu,
  type RowMenuAction,
  RowMenuPlaceholder,
} from "@/design-system/actions/RowMenu"
import {
  CellPlaceholder,
  DataTable,
  type DataTableColumn,
} from "@/design-system/data/DataTable"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { useIsMobile } from "@/design-system/hooks/useIsMobile"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { MemberAvatar } from "@/features/account/avatar/MemberAvatar"
import { useIsOrganizationManager } from "@/features/organization/access"
import { INVITATIONS_PAGE_SIZE } from "@/features/organization/invitationModel"
import { OrganizationInvitationsTable } from "@/features/organization/OrganizationInvitationsTable"
import {
  canManageWorkspace,
  membershipLabel,
} from "@/features/organization/roles"
import { useInvitationActions } from "@/features/organization/useInvitationActions"
import { AddPeopleDialog } from "@/features/people/AddPeopleDialog"
import {
  INHERITED_ACCESS,
  isInheritedMember,
  organizationManagerLabel,
  orgRoleNote,
} from "@/features/people/addPeople"
import type { PersonRow } from "@/features/people/people"
import { personActions } from "@/features/people/personActions"
import { RemovePersonDialog } from "@/features/people/RemovePersonDialog"
import { useMonth, usePeople } from "@/features/people/usePeople"
import { useWorkspaceAction } from "@/features/people/useWorkspaceAction"
import { WorkspaceRoleSelect } from "@/features/people/WorkspaceRoleSelect"
import {
  TopModelCell,
  TopModelPlaceholder,
} from "@/features/usage/TopModelCell"
import { useTopModels } from "@/features/usage/useTopModels"
import {
  useOrganizationContext,
  useOrganizationInvitations,
  useOrganizationMembers,
} from "@/shared/api/organizations"
import { Band } from "@/shared/components/Band"
import { formatNumber, formatTokens, formatUsd } from "@/shared/helpers/format"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"

/**
 * The workspace role, as a select for whoever may change it and as text for
 * anyone else, and under it what their organization role changes about it, or
 * that it is the only reason they are here.
 */
function WorkspaceRoleCell({
  person,
  workspace,
  canChange,
}: {
  person: PersonRow
  workspace: { workspace_id: string; name: string } | null
  canChange: boolean
}) {
  const note = orgRoleNote(person.role, person.workspaceRole)
  return (
    <span className="flex flex-col gap-1">
      {canChange && workspace && person.member.user_id ? (
        <WorkspaceRoleSelect
          name={person.name}
          userId={person.member.user_id}
          orgRole={person.role}
          currentRole={person.workspaceRole ?? "member"}
          workspaceId={workspace.workspace_id}
          workspaceName={workspace.name}
        />
      ) : (
        (organizationManagerLabel(person.role) ??
        membershipLabel(person.workspaceRole ?? ""))
      )}
      {note ? (
        <span className="text-caption whitespace-nowrap" title={note.sentence}>
          {note.short}
        </span>
      ) : null}
      {workspace && isInheritedMember(person.member, workspace.workspace_id) ? (
        <span className="text-caption whitespace-nowrap">
          {INHERITED_ACCESS}
        </span>
      ) : null}
    </span>
  )
}

/** A figure whose read failed: unknown, not zero. */
const UNREAD = <span className="text-subtle">—</span>
const HIDDEN = <span className="text-subtle">Private</span>

/**
 * The people of the selected workspace, one list: its members and the people
 * invited to it, each with their role in the workspace and what they spent
 * this month, read the way Home reads it (spend, tokens, top model). A row
 * opens the person. Whoever manages the workspace adds people to it, changes
 * their role in it and removes them from it here. Organization roles and
 * membership are on Members & roles, which only owners and admins can open.
 */
export function PeoplePage() {
  const navigate = useNavigate()
  const { window, now } = useMonth()
  const people = usePeople(window, now, { inSelectedWorkspace: true })
  const { selected, isSettled, isUnknown } = useSelectedWorkspace()
  const canManageOrganization = useIsOrganizationManager()
  const contextRead = useOrganizationContext()
  const context = contextRead.data
  const roster = useOrganizationMembers().data
  const contextError = contextRead.error
  const canManage = canManageWorkspace(context, selected?.role)
  const [view, setView] = useState<"members" | "invited">("members")
  const invitationActions = useInvitationActions()
  // The table's own first page, so the count and the rows are one read.
  const invitations = useOrganizationInvitations(
    {
      skip: 0,
      limit: INVITATIONS_PAGE_SIZE,
      workspaceId: selected?.workspace_id ?? "",
    },
    canManage && selected !== null,
  )
  const invitedCount =
    invitations.data && !invitations.isPlaceholderData
      ? invitations.data.count
      : undefined
  const showsInvited = canManage && view === "invited"
  const isMobile = useIsMobile()
  // A deployment that records no sessions has none to count.
  const hasSessions = useSurfaces()("traces")
  // Pinned to the workspace it was opened for: a selection that moves closes
  // the draft rather than sending it, or its result, to another workspace.
  const [adding, startAdding, stopAdding] = useWorkspaceAction<{
    workspaceId: string
    name: string
  }>(selected?.workspace_id)
  const [removing, startRemoving, stopRemoving] = useWorkspaceAction<PersonRow>(
    selected?.workspace_id,
  )
  const spendRows = people.rows.flatMap((person) =>
    person.spendRow ? [person.spendRow] : [],
  )
  const topModels = useTopModels({
    rows: spendRows,
    cut: "people",
    window,
    workspaceId: people.workspaceId ?? "",
  })

  const menuFor = (person: PersonRow): RowMenuAction[] => {
    const actions = personActions({
      member: person.member,
      workspaceId: selected?.workspace_id,
      canManageWorkspace: canManage,
      callerMemberId: context?.organization_member_id,
    })
    return [
      ...(actions.remove
        ? [
            {
              id: "remove",
              label: "Remove from workspace…",
              hint: "They stay in the organization",
              icon: FiUserMinus,
              isDestructive: true,
              run: () => startRemoving(person),
            },
          ]
        : []),
    ]
  }

  const columns: DataTableColumn<PersonRow>[] = [
    {
      id: "name",
      header: "Name",
      isRowHeader: true,
      // The name alone, as Home's People cut shows a person: the address is on
      // their page, and the month's columns need the width.
      placeholder: (
        <CellPlaceholder boxClassName="h-[1.625rem]" barClassName="w-28" />
      ),
      cell: (person) => (
        <span className="flex min-w-0 md:max-w-[13rem] items-center gap-2">
          <MemberAvatar
            userId={person.member.user_id}
            face={person.member.avatar_face}
          />
          <span className="truncate text-body" title={person.email}>
            {person.name}
          </span>
        </span>
      ),
    },
    {
      id: "role",
      header: "Workspace role",
      cell: (person) => (
        <WorkspaceRoleCell
          person={person}
          workspace={selected}
          canChange={
            personActions({
              member: person.member,
              workspaceId: selected?.workspace_id,
              canManageWorkspace: canManage,
              callerMemberId: context?.organization_member_id,
            }).changeRole
          }
        />
      ),
    },
    {
      id: "keys",
      header: <span className="whitespace-nowrap">API keys</span>,
      align: "end",
      cell: (person) =>
        person.unread.keys ? (
          UNREAD
        ) : person.apiKeys === undefined ? (
          <span className="whitespace-nowrap text-subtle">Not shown</span>
        ) : (
          <span className="text-mono-caption text-foreground">
            {person.apiKeys}
          </span>
        ),
    },
    {
      id: "spend",
      header: <span className="whitespace-nowrap">Spent this month</span>,
      align: "end",
      cell: (person) =>
        person.isOutsideView ? (
          HIDDEN
        ) : person.unread.spend ? (
          UNREAD
        ) : (
          <span className="text-mono-caption text-foreground">
            {formatUsd(person.spend)}
          </span>
        ),
    },
    {
      id: "tokens",
      header: "Tokens",
      align: "end",
      cell: (person) =>
        person.isOutsideView ? null : person.unread.spend ? (
          UNREAD
        ) : (
          <span className="text-mono-caption text-foreground">
            {formatTokens(person.tokens)}
          </span>
        ),
    },
    {
      id: "model",
      header: "Top model",
      placeholder: <TopModelPlaceholder isInline={isMobile} />,
      cell: (person) =>
        person.isOutsideView ? null : person.unread.spend ? (
          UNREAD
        ) : (
          <TopModelCell
            state={
              person.spendRow ? topModels.get(person.spendRow.id) : undefined
            }
            rowCost={person.spend}
            isInline={isMobile}
          />
        ),
    },
    ...(hasSessions
      ? ([
          {
            id: "sessions",
            header: "Sessions",
            align: "end",
            cell: (person) =>
              person.isOutsideView ? null : person.unread.sessions ? (
                UNREAD
              ) : (
                <span className="text-mono-caption text-foreground">
                  {formatNumber(person.sessions)}
                </span>
              ),
          },
        ] satisfies DataTableColumn<PersonRow>[])
      : []),
    {
      id: "refusals",
      header: "Refusals",
      align: "end",
      cell: (person) =>
        person.isOutsideView ? null : person.unread.refusals ? (
          UNREAD
        ) : (
          <span
            className={`text-mono-caption ${person.refusals > 0 ? "text-danger" : "text-subtle"}`}
          >
            {formatNumber(person.refusals)}
          </span>
        ),
    },
    ...(canManage
      ? ([
          {
            id: "actions",
            header: <span className="sr-only">Actions</span>,
            align: "end",
            placeholder: <RowMenuPlaceholder />,
            cell: (person) => (
              <RowMenu
                label={`Actions for ${person.name}`}
                actions={menuFor(person)}
              />
            ),
          },
        ] satisfies DataTableColumn<PersonRow>[])
      : []),
  ]

  // A context that could not be read says nothing about which workspaces the
  // caller can open, so it is an error, not the empty state below.
  if (isUnknown && !selected) {
    return (
      <>
        <PageIntro title="People" />
        <ErrorBanner error={contextError ?? people.error} />
      </>
    )
  }

  if (isSettled && !selected) {
    return (
      <>
        <PageIntro title="People" />
        <EmptyState
          title="No workspace selected"
          description={
            canManageOrganization
              ? "There is no workspace to open here. Everyone in the organization is on Members & roles."
              : "You do not belong to a workspace in this organization yet. An owner or admin can add you to one."
          }
        />
      </>
    )
  }

  return (
    <>
      <PageIntro
        title="People"
        action={
          selected && canManage ? (
            // Planned against the roster, so not before it is read: an
            // unread roster would make every member look new.
            <Button
              variant="primary"
              isDisabled={roster === undefined}
              onPress={() =>
                selected &&
                startAdding({
                  workspaceId: selected.workspace_id,
                  name: selected.name,
                })
              }
            >
              <FiUserPlus aria-hidden className="size-4" />
              Add people
            </Button>
          ) : undefined
        }
      />
      <ErrorBanner error={people.error} />
      <Band
        title={selected?.name ?? "Workspace"}
        count={canManage || people.isLoading ? undefined : people.rows.length}
        description={
          showsInvited
            ? `Addresses invited to this workspace that nobody has answered yet. ${
                canManageOrganization
                  ? "Send an invitation again or cancel it from its row."
                  : "An organization owner or admin can send one again or cancel it."
              }`
            : `This month is ${window.label}. Refusals are requests the gateway refused: over a spend limit, blocked, or for a model the key may not use.${
                canManage
                  ? ""
                  : " You see only your own usage in this workspace."
              }${
                people.rows.some((person) => person.apiKeys === undefined)
                  ? " Each person sees only their own API keys."
                  : ""
              }`
        }
      >
        {canManage ? (
          <TabRow wraps>
            <Tab isActive={!showsInvited} onPress={() => setView("members")}>
              Members{" "}
              {people.isLoading ? null : (
                <span className="text-subtle tabular-nums">
                  {people.rows.length}
                </span>
              )}
            </Tab>
            <Tab isActive={showsInvited} onPress={() => setView("invited")}>
              Invited{" "}
              {invitedCount === undefined ? null : (
                <span className="text-subtle tabular-nums">{invitedCount}</span>
              )}
            </Tab>
          </TabRow>
        ) : null}
        {showsInvited && selected ? (
          <OrganizationInvitationsTable
            key={selected.workspace_id}
            actions={invitationActions}
            workspaceId={selected.workspace_id}
            canAct={canManageOrganization}
          />
        ) : (
          <TableScrollFrame className="otari-spend-table">
            <DataTable
              ariaLabel="People"
              columns={columns}
              rows={people.isLoading ? [] : people.rows}
              isLoading={people.isLoading}
              // A row per person once the roster is in, before their figures.
              // Before it, one: the caller's, which is nearly always listed.
              loadingRows={roster ? people.rows.length : 1}
              getRowKey={(person) => person.id}
              onRowAction={(personId) =>
                void navigate({
                  to: "/people/$personId",
                  params: { personId },
                })
              }
              emptyContent={
                // Not null, which the phone layout reads as "No rows."
                people.error ? (
                  ""
                ) : (
                  <EmptyMessage>Nobody is here yet.</EmptyMessage>
                )
              }
              mobileLayout="cards"
            />
          </TableScrollFrame>
        )}
        {canManageOrganization ? (
          <p className="text-caption">
            Organization roles are on{" "}
            <Link
              to="/organization/members"
              className="text-link underline max-sm:inline-flex max-sm:min-h-11 max-sm:items-center"
            >
              Members &amp; roles
            </Link>
            .
          </p>
        ) : null}
      </Band>
      {invitationActions.dialogs}
      {adding && roster ? (
        <AddPeopleDialog
          key={adding.workspaceId}
          isOpen
          onOpenChange={(open) => {
            if (!open) stopAdding()
          }}
          workspaceId={adding.workspaceId}
          workspaceName={adding.name}
          members={roster}
          canInvite={canManageOrganization}
        />
      ) : null}
      {removing && selected ? (
        <RemovePersonDialog
          person={removing}
          workspaceId={selected.workspace_id}
          workspaceName={selected.name}
          isOpen
          onOpenChange={(open) => {
            if (!open) stopRemoving()
          }}
        />
      ) : null}
    </>
  )
}
