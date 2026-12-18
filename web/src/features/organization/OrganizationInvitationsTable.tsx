import { useState } from "react"

import type { OrganizationInvitation } from "@/client"
import { RowMenu } from "@/design-system/actions/RowMenu"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { TablePagination } from "@/design-system/data/TablePagination"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Dot } from "@/design-system/indicators/Dot"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import {
  isManagementRole,
  membershipLabel,
} from "@/features/organization/roles"
import type { InvitationActions } from "@/features/organization/useInvitationActions"
import { useOrganizationInvitations } from "@/shared/api/organizations"
import { useWorkspaces } from "@/shared/api/workspaces"
import { formatDateTime } from "@/shared/helpers/format"

const workspaceList = new Intl.ListFormat("en-US", { type: "conjunction" })

/** The page size the table opens at, which a count read elsewhere can share. */
export const INVITATIONS_PAGE_SIZE = 25

function StateMark({ state }: { state: OrganizationInvitation["state"] }) {
  const expired = state === "expired"
  return (
    <span
      className={`flex items-center gap-2 text-mono-caption ${expired ? "text-muted" : "text-subtle"}`}
    >
      <Dot className={expired ? "bg-warning" : "bg-text-subtle"} />
      {expired ? "EXPIRED" : "INVITED"}
    </span>
  )
}

/** Who last sent the invitation, named as the roster names a member. */
export function senderLabel(invitation: OrganizationInvitation): string {
  const sender = invitation.invited_by
  if (sender === null) return "A deleted account"
  return sender.full_name || sender.email || sender.user_id
}

/**
 * The role an invitation brings someone into one workspace with: an
 * organization owner or admin is in every workspace by that role, anyone else
 * by the role the invitation offers there.
 */
export function roleInWorkspace(
  invitation: OrganizationInvitation,
  workspaceId: string,
): string {
  if (isManagementRole(invitation.role)) {
    return `Organization ${invitation.role}`
  }
  const placement = invitation.workspaces.find(
    (one) => one.workspace_id === workspaceId,
  )
  return placement ? membershipLabel(placement.role) : ""
}

/**
 * The addresses this organization has invited and nobody has answered, or with
 * `workspaceId` those it has invited into that workspace.
 *
 * Its own list rather than rows among the members: an invitation names an
 * address, and until it is accepted there is no account to carry a role, a
 * spend or a key.
 *
 * `canAct` offers Send again and Cancel invitation, which manage the
 * organization: a caller passes it only for an organization owner or admin.
 * Anyone else who may read the list, an owner or admin of the workspace, reads
 * it without them.
 *
 * `actions` belong to the page, which renders their dialogs, so an answer on
 * its way still lands when the page swaps this table for another view or
 * another workspace's list.
 */
export function OrganizationInvitationsTable({
  actions,
  workspaceId = "",
  canAct = true,
}: {
  actions: InvitationActions
  workspaceId?: string
  canAct?: boolean
}) {
  const [page, setPage] = useState(0)
  const [pageSize, setPageSize] = useState(INVITATIONS_PAGE_SIZE)
  const invitations = useOrganizationInvitations({
    skip: page * pageSize,
    limit: pageSize,
    workspaceId,
  })
  const rows = invitations.data?.data ?? []
  const isScoped = workspaceId !== ""

  // Canceling the last row on a page leaves it empty while earlier pages still
  // hold rows. Adjusted during render, as `TablePagination` adjusts its own box.
  if (
    page > 0 &&
    invitations.data &&
    !invitations.isFetching &&
    rows.length === 0
  ) {
    setPage(page - 1)
  }
  // Reading every workspace is the shape `paging.ts` warns against, so it waits
  // until a row on this page actually names one.
  const workspaces = useWorkspaces(
    !isScoped && rows.some((one) => one.workspaces.length > 0),
  )

  const names = new Map(
    (workspaces.data ?? []).map((one) => [one.id, one.name] as const),
  )

  const columns: DataTableColumn<OrganizationInvitation>[] = [
    {
      id: "email",
      header: "Address",
      isRowHeader: true,
      cell: (one) => <span className="break-all">{one.email}</span>,
    },
    ...(isScoped
      ? ([
          {
            id: "role",
            header: "Workspace role",
            cell: (one) => roleInWorkspace(one, workspaceId),
          },
        ] satisfies DataTableColumn<OrganizationInvitation>[])
      : ([
          {
            id: "role",
            header: "Organization role",
            cell: (one) => membershipLabel(one.role),
          },
          {
            id: "workspaces",
            header: "Workspaces",
            cell: (one) =>
              one.workspaces.length === 0 ? (
                <span className="text-caption">None</span>
              ) : (
                workspaceList.format(
                  one.workspaces.map(
                    (place) =>
                      names.get(place.workspace_id) ?? place.workspace_id,
                  ),
                )
              ),
          },
        ] satisfies DataTableColumn<OrganizationInvitation>[])),
    {
      id: "sender",
      header: "Invited by",
      cell: (one) => (
        <span
          className={`break-all ${one.invited_by === null ? "text-subtle" : ""}`}
        >
          {senderLabel(one)}
        </span>
      ),
    },
    {
      id: "state",
      header: "Status",
      cell: (one) => <StateMark state={one.state} />,
    },
    {
      id: "expires",
      header: "Link expires",
      cell: (one) => formatDateTime(one.expires_at),
    },
    ...(canAct
      ? ([
          {
            id: "actions",
            header: "Actions",
            cell: (one) => (
              <RowMenu
                label={`Actions for ${one.email}`}
                actions={actions.actionsFor(one)}
              />
            ),
          },
        ] satisfies DataTableColumn<OrganizationInvitation>[])
      : []),
  ]

  return (
    <>
      <ErrorBanner error={invitations.error ?? actions.error} />

      <TableScrollFrame className="otari-invitations-table">
        <DataTable
          mobileLayout="cards"
          ariaLabel="Invitations"
          columns={columns}
          rows={rows}
          getRowKey={(one) => one.id}
          isLoading={invitations.isPending && !invitations.data}
          emptyContent={
            isScoped
              ? "Nobody is waiting on an invitation to this workspace."
              : "Nobody is waiting on an invitation."
          }
        />
      </TableScrollFrame>

      <TablePagination
        page={page}
        pageSize={pageSize}
        total={invitations.data?.count ?? null}
        rowsOnPage={rows.length}
        onPageChange={setPage}
        onPageSizeChange={(size) => {
          setPageSize(size)
          setPage(0)
        }}
        isFetching={invitations.isFetching}
      />
    </>
  )
}
