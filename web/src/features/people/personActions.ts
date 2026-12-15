import type { OrganizationMember } from "@/client"

interface PersonActions {
  /** Change the role they hold in the workspace. */
  changeRole: boolean
  /** Take them out of the workspace; they stay in the organization. */
  remove: boolean
  /** Withdraw the invitation that would bring them in. */
  revoke: boolean
}

/**
 * What the caller may do to a person on a workspace's People list. Someone in
 * the workspace has their workspace role changed or is removed from it, by
 * anyone who manages the workspace. An invitation is the organization's, so
 * only an organization owner or admin withdraws it. Their organization role
 * and membership are Members & roles' to change.
 */
export function personActions({
  member,
  workspaceId,
  canManageWorkspace,
  canManageOrganization,
}: {
  member: OrganizationMember
  workspaceId: string | undefined
  canManageWorkspace: boolean
  canManageOrganization: boolean
}): PersonActions {
  const none = { changeRole: false, remove: false, revoke: false }
  if (workspaceId === undefined) return none
  if (member.status === "invited") {
    const isInvitedHere = (member.pending_workspaces ?? []).some(
      (one) => one.workspace_id === workspaceId,
    )
    return {
      ...none,
      revoke:
        canManageOrganization && isInvitedHere && Boolean(member.invitation_id),
    }
  }
  const isHere =
    member.status === "active" &&
    Boolean(member.user_id) &&
    (member.workspaces ?? []).some((one) => one.workspace_id === workspaceId)
  return {
    changeRole: canManageWorkspace && isHere,
    remove: canManageWorkspace && isHere,
    revoke: false,
  }
}
