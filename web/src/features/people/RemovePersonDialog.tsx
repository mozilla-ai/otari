import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import type { PersonRow } from "@/features/people/people"
import { useRemoveWorkspaceMember } from "@/shared/api/workspaces"

/** Take someone out of one workspace. They stay in the organization. */
export function RemovePersonDialog({
  person,
  workspaceId,
  workspaceName,
  isOpen,
  onOpenChange,
}: {
  person: PersonRow
  workspaceId: string
  workspaceName: string
  isOpen: boolean
  onOpenChange: (open: boolean) => void
}) {
  const remove = useRemoveWorkspaceMember()
  const userId = person.member.user_id
  const done = { onSuccess: () => onOpenChange(false) }
  // Closing mid-request would unmount this before its error could show.
  const setOpen = (open: boolean) => {
    if (open || !remove.isPending) onOpenChange(open)
  }
  return (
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
