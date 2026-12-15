import { useState } from "react"
import type { WorkspaceMemberRole } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { membershipLabel } from "@/features/organization/roles"
import {
  asWorkspaceRole,
  WORKSPACE_ROLE_OPTIONS,
} from "@/features/people/addPeople"
import { useUpdateWorkspaceMemberRole } from "@/shared/api/workspaces"

/**
 * Change someone's role in one workspace. Their organization role is not
 * touched; that is set on Members & roles.
 */
export function ChangeWorkspaceRoleDialog({
  name,
  userId,
  currentRole,
  orgRole,
  workspaceId,
  workspaceName,
  onClose,
}: {
  name: string
  userId: string
  currentRole: string
  /** Their organization role: an owner or admin still creates keys as a Viewer. */
  orgRole: string
  workspaceId: string
  workspaceName: string
  onClose: () => void
}) {
  const update = useUpdateWorkspaceMemberRole()
  const [role, setRole] = useState<WorkspaceMemberRole>(
    asWorkspaceRole(currentRole) ?? "member",
  )
  return (
    <FormDialog
      isOpen
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      size="sm"
      title={`${name}’s role in ${workspaceName}`}
      description="Their role in the organization stays as it is."
      submitLabel="Change role"
      isPending={update.isPending}
      error={update.error}
      isDirty={role !== currentRole}
      isSubmitDisabled={role === currentRole}
      onSubmit={() =>
        update.mutate({ workspaceId, userId, role }, { onSuccess: onClose })
      }
    >
      <RadioGroup
        label="Workspace role"
        value={role}
        onChange={(value) => setRole(asWorkspaceRole(value) ?? role)}
        options={WORKSPACE_ROLE_OPTIONS}
      />
      {role === "viewer" && currentRole !== "viewer" ? (
        <p className="text-caption">
          The API keys they created in {workspaceName} stop working. They can
          turn them back on if they get a higher role here again.
          {orgRole === "owner" || orgRole === "admin"
            ? ` As an organization ${membershipLabel(orgRole)}, they can still create new ones here.`
            : null}
        </p>
      ) : null}
    </FormDialog>
  )
}
