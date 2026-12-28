import { type ReactNode, useEffect, useState } from "react"
import { FiSend, FiXCircle } from "react-icons/fi"

import type {
  IssuedInvitation,
  OrganizationInvitation,
  ResendRefusal,
} from "@/client"
import type { RowMenuAction } from "@/design-system/actions/RowMenu"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { InvitationLinkDialog } from "@/features/organization/InvitationLinkDialog"
import {
  useCancelOrganizationMemberInvitation,
  useOrganizationContext,
  useResendOrganizationMemberInvitation,
} from "@/shared/api/organizations"
import { formatDateTime } from "@/shared/helpers/format"
import { useToast } from "@/shared/hooks/useToast"

/** Why this caller cannot send this invitation again, as a sentence for the disabled control. */
export function resendRefusal(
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

/**
 * Why this caller cannot cancel this invitation, or undefined where they may.
 * The server answers the same: an organization owner or admin cancels, and an
 * invitation for the owner role only an owner.
 */
export function cancelRefusal(
  invitation: Pick<OrganizationInvitation, "role">,
  callerRole: string | undefined,
): string | undefined {
  if (callerRole === "owner") return undefined
  if (callerRole !== "admin") {
    return "Only an organization owner or admin can cancel it."
  }
  return invitation.role === "owner"
    ? "An owner invitation is an owner's to cancel."
    : undefined
}

export interface InvitationActions {
  actionsFor: (invitation: OrganizationInvitation) => RowMenuAction[]
  dialogs: ReactNode
  /** A Send again that failed, naming the address it was for. */
  error: Error | null
  /**
   * A Send again or a cancel is on its way. Its answer opens a dialog from
   * `dialogs`, so the caller stays on screen until it lands.
   */
  isPending: boolean
  /** Forgets a Send again that failed, and leaves one on its way alone. */
  clearError: () => void
}

/**
 * Send again and Cancel invitation for any invitation, with the dialogs they
 * open: the new link when nobody was emailed, and a confirmation before a link
 * stops working. Owned by the surface that lists the actions, which renders
 * `dialogs` once beside them; both go when that surface goes.
 */
export function useInvitationActions(): InvitationActions {
  const [canceling, setCanceling] = useState<OrganizationInvitation>()
  const [resending, setResending] = useState({ email: "", organizationId: "" })
  const [resent, setResent] = useState<{
    issued: IssuedInvitation
    organizationId: string
  }>()
  const toast = useToast()
  const organization = useOrganizationContext().data
  const callerRole = organization?.role
  const organizationId = organization?.organization.id ?? ""
  // Switching organization keeps the page mounted, so an answer from the one
  // left behind is dropped rather than shown under the new one.
  if (resent && resent.organizationId !== organizationId) setResent(undefined)
  // Raised from state rather than from the answer, so the check above has run.
  useEffect(() => {
    if (!resent || resent.issued.accept_link !== null) return
    // Nothing to hand over, so the only sign it worked is this.
    toast.show({
      title: "Invitation sent again",
      description: resent.issued.email,
    })
    setResent(undefined)
  }, [resent, toast])
  const cancel = useCancelOrganizationMemberInvitation()
  const resend = useResendOrganizationMemberInvitation()
  // One request at a time, so an answer cannot land on another's dialog.
  const isPending = resend.isPending || cancel.isPending

  const actionsFor = (one: OrganizationInvitation): RowMenuAction[] => {
    const cannotCancel = cancelRefusal(one, callerRole)
    return [
      {
        id: "resend",
        label: "Send again",
        icon: FiSend,
        isDisabled: one.resend.refusal !== null || isPending,
        hint:
          one.resend.refusal === null
            ? undefined
            : resendRefusal(one.resend.refusal, one.resend.available_at),
        run: () => {
          const askedIn = organizationId
          setResending({ email: one.email, organizationId: askedIn })
          resend.mutate(one.id, {
            onSuccess: (issued) =>
              setResent({ issued, organizationId: askedIn }),
          })
        },
      },
      {
        id: "cancel",
        label: "Cancel invitation",
        icon: FiXCircle,
        isDestructive: true,
        isDisabled: cannotCancel !== undefined || isPending,
        hint: cannotCancel,
        run: () => {
          // The dialog shows this mutation's error, which until now belonged
          // to whichever invitation was answered before it.
          cancel.reset()
          setCanceling(one)
        },
      },
    ]
  }

  const dialogs = (
    <>
      {resent?.issued.accept_link ? (
        <InvitationLinkDialog
          email={resent.issued.email}
          acceptLink={resent.issued.accept_link}
          expiresAt={resent.issued.invitation.expires_at}
          isOpen
          onClose={() => setResent(undefined)}
          title="Share the new link"
        />
      ) : null}
      <ConfirmDialog
        isOpen={canceling !== undefined}
        onOpenChange={(open) => {
          // Held open until the cancel answers, so its failure shows here.
          if (!open && !cancel.isPending) setCanceling(undefined)
        }}
        heading="Cancel this invitation?"
        body={`The link stops working, and ${canceling?.email ?? "this address"} leaves this list. The same address can be invited again.`}
        confirmLabel="Cancel invitation"
        isPending={cancel.isPending}
        error={cancel.error}
        onConfirm={() => {
          if (canceling) {
            cancel.mutate(canceling.id, {
              onSuccess: () => setCanceling(undefined),
            })
          }
        }}
      />
    </>
  )

  return {
    actionsFor,
    dialogs,
    error:
      resend.error && resending.organizationId === organizationId
        ? new Error(
            `${resending.email} was not sent again. ${resend.error.message}`,
          )
        : null,
    isPending,
    clearError: () => {
      if (resend.isError) resend.reset()
    },
  }
}
