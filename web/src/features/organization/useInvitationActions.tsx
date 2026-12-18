import { type ReactNode, useState } from "react"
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

/**
 * Send again and Cancel invitation for any invitation, with the dialogs they
 * open: one link to share when nobody was emailed, and a confirmation before a
 * link stops working. Render `dialogs` once beside whatever lists the actions.
 */
export function useInvitationActions(): {
  actionsFor: (invitation: OrganizationInvitation) => RowMenuAction[]
  dialogs: ReactNode
  error: Error | null
  /** A resend is on its way; its answer opens a dialog this caller renders. */
  isPending: boolean
  /** Forgets the last resend's error. */
  reset: () => void
} {
  const [canceling, setCanceling] = useState<OrganizationInvitation>()
  const [resent, setResent] = useState<IssuedInvitation>()
  const toast = useToast()
  const callerRole = useOrganizationContext().data?.role
  const cancel = useCancelOrganizationMemberInvitation()
  const resend = useResendOrganizationMemberInvitation()

  const actionsFor = (one: OrganizationInvitation): RowMenuAction[] => {
    const cannotCancel = cancelRefusal(one, callerRole)
    return [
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
        isDisabled: cannotCancel !== undefined,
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

  return {
    actionsFor,
    dialogs,
    error: resend.error,
    isPending: resend.isPending,
    reset: resend.reset,
  }
}
