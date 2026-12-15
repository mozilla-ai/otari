import type { WorkspaceMemberRole } from "@/client"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { membershipLabel } from "@/features/organization/roles"
import {
  asWorkspaceRole,
  orgRoleNote,
  WORKSPACE_ROLE_OPTIONS,
} from "@/features/people/addPeople"
import { useWorkspaceAction } from "@/features/people/useWorkspaceAction"
import { useUpdateWorkspaceMemberRole } from "@/shared/api/workspaces"

const OPTIONS = WORKSPACE_ROLE_OPTIONS.map(({ value, label }) => ({
  value,
  label,
}))

/** A change that asks first: more reach here, or keys turned off. */
function asksFirst(role: WorkspaceMemberRole): boolean {
  return role === "admin" || role === "owner" || role === "viewer"
}

/**
 * The confirmation for a change that asks first, worded for the workspace:
 * what the role can do here and, for Viewer, which keys stop.
 */
export function workspaceRoleConfirm({
  name,
  role,
  orgRole,
  workspaceName,
}: {
  name: string
  role: WorkspaceMemberRole
  orgRole: string
  workspaceName: string
}): { heading: string; body: string; confirmLabel: string } {
  const managesOrganization = orgRole === "owner" || orgRole === "admin"
  // What their organization role changes about this one, where it does.
  const note = orgRoleNote(orgRole, role)?.sentence
  const withNote = (text: string) =>
    note && role !== "viewer" ? `${text} ${note}` : text
  switch (role) {
    case "owner":
      return {
        heading: `Make ${name} an owner of ${workspaceName}?`,
        body: withNote(
          `Owners of ${workspaceName} can do everything an admin can here: add and remove people, change their roles, and set this workspace’s limits and providers.`,
        ),
        confirmLabel: "Make owner",
      }
    case "viewer":
      return {
        heading: `Make ${name} a viewer of ${workspaceName}?`,
        body: [
          managesOrganization
            ? `Viewers see ${workspaceName}’s sessions and spend.`
            : `Viewers see ${workspaceName}’s sessions and spend but cannot create API keys here.`,
          `The API keys they created in ${workspaceName} stop working. They can turn them back on if they get a higher role here again.`,
          managesOrganization
            ? `As an organization ${membershipLabel(orgRole)}, they can still create new ones here.`
            : "",
        ]
          .filter(Boolean)
          .join(" "),
        confirmLabel: "Make viewer",
      }
    default:
      return {
        heading: `Make ${name} an admin of ${workspaceName}?`,
        body: withNote(
          `Admins of ${workspaceName} can add and remove people here, change their roles, and set this workspace’s limits and providers.`,
        ),
        confirmLabel: "Make admin",
      }
  }
}

/**
 * Someone's role in one workspace, changed where it is shown. Member applies
 * at once; Admin, Owner and Viewer ask first. A confirmation belongs to the
 * workspace it was opened in, and closes if the selection moves. A refused
 * change says why, and the control keeps showing the role they still hold.
 */
export function WorkspaceRoleSelect({
  name,
  userId,
  orgRole,
  currentRole,
  workspaceId,
  workspaceName,
  label,
}: {
  name: string
  userId: string
  orgRole: string
  currentRole: string
  workspaceId: string
  workspaceName: string
  /** A visible label; without one the control is named for the person. */
  label?: string
}) {
  const update = useUpdateWorkspaceMemberRole()
  const [asked, ask, dismiss] =
    useWorkspaceAction<WorkspaceMemberRole>(workspaceId)
  const apply = (role: WorkspaceMemberRole) =>
    update.mutate({ workspaceId, userId, role }, { onSuccess: dismiss })
  const confirm = asked
    ? workspaceRoleConfirm({ name, role: asked, orgRole, workspaceName })
    : undefined
  return (
    <span className="flex flex-col gap-1">
      <FilterSelect
        label={label}
        ariaLabel={`Workspace role for ${name}`}
        value={currentRole}
        disabled={update.isPending}
        options={OPTIONS}
        onChange={(value) => {
          const role = asWorkspaceRole(value)
          if (!role || role === currentRole) return
          update.reset()
          if (asksFirst(role)) ask(role)
          else apply(role)
        }}
      />
      {update.error && !asked ? (
        <span role="alert" className="text-caption text-danger">
          {errorMessage(update.error)}
        </span>
      ) : null}
      <ConfirmDialog
        isOpen={confirm !== undefined}
        onOpenChange={(open) => {
          if (!open) {
            dismiss()
            update.reset()
          }
        }}
        heading={confirm?.heading ?? ""}
        body={confirm?.body ?? ""}
        confirmLabel={confirm?.confirmLabel ?? ""}
        confirmVariant={asked === "viewer" ? "danger" : "primary"}
        isPending={update.isPending}
        // A refusal stays in the dialog, beside the choice it refused.
        error={update.error}
        onConfirm={() => {
          if (asked) apply(asked)
        }}
      />
    </span>
  )
}
