import { type ReactNode, useEffect, useRef, useState } from "react"
import { FiSend, FiXCircle } from "react-icons/fi"

import type { OrganizationInvitation, ResendRefusal } from "@/client"
import type { RowMenuAction } from "@/design-system/actions/RowMenu"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { useShowIssuedInvitation } from "@/features/organization/InvitationLinks"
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
  error: Error | null
  /** A resend is on its way, and a failure would show beside this caller. */
  isPending: boolean
  /** Forgets a resend that failed, and leaves one still on its way alone. */
  clearError: () => void
}

/**
 * Send again and Cancel invitation for any invitation. A resend's link opens
 * from `InvitationLinksProvider`, so it lands even if this caller is gone;
 * `dialogs` is the confirmation before a link stops working, rendered once
 * beside whatever lists the actions.
 */
export function useInvitationActions(): InvitationActions {
  const [canceling, setCanceling] = useState<OrganizationInvitation>()
  // Read from a failure that can land after this caller re-rendered or
  // unmounted: which confirmation is on screen, and who each cancel was for.
  const shownId = useRef("")
  const addresses = useRef(new Map<string, string>())
  useEffect(
    () => () => {
      shownId.current = ""
    },
    [],
  )
  const show = (one: OrganizationInvitation | undefined) => {
    shownId.current = one?.id ?? ""
    setCanceling(one)
  }
  const toast = useToast()
  const callerRole = useOrganizationContext().data?.role
  const cancel = useCancelOrganizationMemberInvitation((error, id) => {
    // An open confirmation for it shows the error itself.
    if (shownId.current === id) return
    toast.show({
      title: `${addresses.current.get(id) ?? "An invitation"} was not canceled`,
      description: error.message,
    })
  })
  const resend = useResendOrganizationMemberInvitation(
    useShowIssuedInvitation(),
  )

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
        run: () => resend.mutate(one.id),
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
          // to whichever invitation was answered before it. A cancel still on
          // its way is left alone, so its answer still lands.
          if (!cancel.isPending) cancel.reset()
          show(one)
        },
      },
    ]
  }

  const dialogs = (
    <>
      <ConfirmDialog
        isOpen={canceling !== undefined}
        onOpenChange={(open) => {
          if (!open) show(undefined)
        }}
        heading="Cancel this invitation?"
        body={`The link stops working, and ${canceling?.email ?? "this address"} leaves this list. The same address can be invited again.`}
        confirmLabel="Cancel invitation"
        isPending={cancel.isPending && cancel.variables === canceling?.id}
        error={cancel.variables === canceling?.id ? cancel.error : null}
        onConfirm={() => {
          if (canceling) {
            const answered = canceling.id
            addresses.current.set(answered, canceling.email)
            cancel.mutate(answered, {
              // The dialog is dismissable while the request is in flight, so
              // this closes only the invitation it was opened for.
              onSuccess: () => {
                if (shownId.current === answered) show(undefined)
              },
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
    clearError: () => {
      if (resend.isError) resend.reset()
    },
  }
}
