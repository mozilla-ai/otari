import { useState } from "react"
import { FiSend, FiXCircle } from "react-icons/fi"

import type {
  IssuedInvitation,
  OrganizationInvitation,
  ResendRefusal,
} from "@/client"
import { RowMenu } from "@/design-system/actions/RowMenu"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { TablePagination } from "@/design-system/data/TablePagination"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Dot } from "@/design-system/indicators/Dot"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { InvitationLinkDialog } from "@/features/organization/InvitationLinkDialog"
import { membershipLabel } from "@/features/organization/roles"
import {
  useCancelOrganizationMemberInvitation,
  useOrganizationInvitations,
  useResendOrganizationMemberInvitation,
} from "@/shared/api/organizations"
import { useWorkspaces } from "@/shared/api/workspaces"
import { formatDateTime } from "@/shared/helpers/format"
import { useToast } from "@/shared/hooks/useToast"

const workspaceList = new Intl.ListFormat("en-US", { type: "conjunction" })

/** Why this caller cannot send this invitation again, as a sentence for the disabled control. */
function resendRefusal(
  refusal: ResendRefusal,
  availableAt: string | null,
): string {
  switch (refusal) {
    case "organization_admins_only":
      return "Only an organization owner or admin can send it again."
    case "owner_role":
      return "An owner invitation is an owner's to send again."
    case "sso_enforced":
      return "This organization's members arrive through its own connection, so invitations are not sent."
    case "limit_spent":
      return "This invitation has been sent as many times as this deployment allows."
    case "too_soon":
      return availableAt === null
        ? "It was sent a moment ago."
        : `It was sent a moment ago. You can send it again from ${formatDateTime(availableAt)}.`
  }
}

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

/**
 * The addresses this organization has invited and nobody has answered.
 *
 * Its own list rather than rows in Members and roles: an invitation names an
 * address, and until it is accepted there is no account to carry a role, a
 * spend or a key.
 *
 * NOTE: Every action here manages the organization, so a caller must mount this
 * only for someone who may.
 */
export function OrganizationInvitationsTable() {
  const [page, setPage] = useState(0)
  const [pageSize, setPageSize] = useState(25)
  const [canceling, setCanceling] = useState<OrganizationInvitation>()
  const [resent, setResent] = useState<IssuedInvitation>()
  const toast = useToast()
  const invitations = useOrganizationInvitations({
    skip: page * pageSize,
    limit: pageSize,
  })
  const cancel = useCancelOrganizationMemberInvitation()
  const resend = useResendOrganizationMemberInvitation()
  const rows = invitations.data?.data ?? []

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
  // until a row on this page actually offers one.
  const workspaces = useWorkspaces(
    rows.some((one) => one.workspaces.length > 0),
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
              (place) => names.get(place.workspace_id) ?? place.workspace_id,
            ),
          )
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
    {
      id: "actions",
      header: "Actions",
      cell: (one) => (
        <RowMenu
          label={`Actions for ${one.email}`}
          actions={[
            {
              id: "resend",
              label: "Send again",
              icon: FiSend,
              isDisabled: one.resend.refusal !== null || resend.isPending,
              hint:
                one.resend.refusal === null
                  ? undefined
                  : resendRefusal(one.resend.refusal, one.resend.available_at),
              run: () => {
                resend.mutate(one.id, {
                  onSuccess: (issued) => {
                    if (issued.accept_link === null) {
                      // Nothing to hand over, so the only sign it worked is this.
                      toast.show({
                        title: "Invitation sent again",
                        description: issued.email,
                      })
                      return
                    }
                    setResent(issued)
                  },
                })
              },
            },
            {
              id: "cancel",
              label: "Cancel invitation",
              icon: FiXCircle,
              isDestructive: true,
              run: () => {
                // The dialog shows this mutation's error, which until now
                // belonged to whichever invitation was answered before it.
                cancel.reset()
                setCanceling(one)
              },
            },
          ]}
        />
      ),
    },
  ]

  return (
    <>
      <ErrorBanner error={invitations.error ?? resend.error} />

      <TableScrollFrame className="otari-invitations-table">
        <DataTable
          mobileLayout="cards"
          ariaLabel="Invitations"
          columns={columns}
          rows={rows}
          getRowKey={(one) => one.id}
          isLoading={invitations.isPending && !invitations.data}
          emptyContent="Nobody is waiting on an invitation."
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

      {resent?.accept_link ? (
        <InvitationLinkDialog
          email={resent.email}
          acceptLink={resent.accept_link}
          expiresAt={resent.invitation.expires_at}
          isOpen
          onClose={() => setResent(undefined)}
          title="Share the new link"
        />
      ) : null}

      <ConfirmDialog
        isOpen={canceling !== undefined}
        onOpenChange={(open) => {
          if (!open) setCanceling(undefined)
        }}
        heading="Cancel this invitation?"
        body={`The link stops working, and ${canceling?.email ?? "this address"} leaves this list. The same address can be invited again.`}
        confirmLabel="Cancel invitation"
        isPending={cancel.isPending}
        error={cancel.error}
        onConfirm={() => {
          if (canceling) {
            const answered = canceling.id
            cancel.mutate(answered, {
              // The dialog is dismissable while the request is in flight, so
              // this closes only the invitation it was opened for.
              onSuccess: () =>
                setCanceling((shown) =>
                  shown?.id === answered ? undefined : shown,
                ),
            })
          }
        }}
      />
    </>
  )
}
