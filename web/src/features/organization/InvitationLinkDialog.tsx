import { CopyableValue } from "@/design-system/actions/CopyField"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { absoluteDashboardLink } from "@/shared/helpers/dashboardLink"
import { formatDateTime } from "@/shared/helpers/format"

/**
 * The link to hand over, after an invitation this deployment cannot send.
 *
 * NOTE: Open it only where a link came back. Nothing here knows whether a
 * message arrived, so it must not claim one did.
 */
export function InvitationLinkDialog({
  email,
  acceptLink,
  expiresAt,
  isOpen,
  onClose,
  title,
}: {
  email: string
  acceptLink: string
  expiresAt: string
  isOpen: boolean
  onClose: () => void
  title: string
}) {
  const link = absoluteDashboardLink(acceptLink)
  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={title}
      isDismissable={false}
      submitLabel="Done"
      hideCancel
      onSubmit={onClose}
      isPending={false}
    >
      <InfoBanner>
        This deployment cannot send the invitation, so share this link with{" "}
        <strong>{email}</strong> yourself.
      </InfoBanner>
      <CopyableValue value={link} label="Accept link">
        <span className="break-all text-xs">{link}</span>
      </CopyableValue>
      <p className="text-caption">
        It names {email} and admits that address alone, so send it only to them.
        It works once, until {formatDateTime(expiresAt)}. Send the invitation
        again from the invited list for a new one.
      </p>
    </FormDialog>
  )
}
