import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import type { PersonRow } from "@/features/people/people"
import { useCancelOrganizationMemberInvitation } from "@/shared/api/organizations"
import { useRemoveWorkspaceMember } from "@/shared/api/workspaces"

/**
 * Take someone out of one workspace, or withdraw the invitation that would
 * bring them into it. A member removed from the workspace stays in the
 * organization; an invitation withdrawn stops working everywhere it reaches.
 */
export function RemovePersonDialog({
  person,
  workspaceId,
  workspaceName,
  isOpen,
  onOpenChange,
  onDone,
}: {
  person: PersonRow
  workspaceId: string
  workspaceName: string
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  /** After it worked, for a page that should leave the person behind. */
  onDone?: () => void
}) {
  const remove = useRemoveWorkspaceMember()
  const cancel = useCancelOrganizationMemberInvitation()
  const userId = person.member.user_id
  const invitationId = person.member.invitation_id
  const done = {
    onSuccess: () => {
      onOpenChange(false)
      onDone?.()
    },
  }
  // Closing mid-request would unmount this, and lose what `onDone` is for.
  const isPending = remove.isPending || cancel.isPending
  const setOpen = (open: boolean) => {
    if (open || !isPending) onOpenChange(open)
  }
  return person.isInvited ? (
    <ConfirmDialog
      isOpen={isOpen}
      onOpenChange={setOpen}
      heading={`Revoke ${person.name}’s invitation?`}
      body="Their invitation to the organization stops working, and they leave this list. You can invite them again later."
      confirmLabel="Revoke invitation"
      isPending={cancel.isPending}
      error={cancel.error}
      onConfirm={() => {
        if (invitationId) cancel.mutate(invitationId, done)
      }}
    />
  ) : (
    <ConfirmDialog
      isOpen={isOpen}
      onOpenChange={setOpen}
      heading={`Remove ${person.name} from ${workspaceName}?`}
      body={`They stay in the organization and can be added back. Their API keys for ${workspaceName} stop working.`}
      confirmLabel="Remove from workspace"
      isPending={remove.isPending}
      error={remove.error}
      onConfirm={() => {
        if (userId) remove.mutate({ workspaceId, userId }, done)
      }}
    />
  )
}
