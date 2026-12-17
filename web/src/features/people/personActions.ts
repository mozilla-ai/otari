import type { OrganizationMember } from "@/client"
import { isManagementRole } from "@/features/organization/roles"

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
 * only an organization owner or admin withdraws it, and one that would make
 * someone an owner only an owner. Their organization role and membership are
 * Members & roles' to change.
 *
 * An organization owner or admin is a member of every workspace by that role,
 * so neither is offered for them: removing one would leave them in it. A limit
 * or a role of their own in a workspace is Edit member's, on Members & roles.
 *
 * Nothing on the caller's own row: the server lets a workspace manager lower
 * their own role or remove themselves, and for someone who manages only this
 * workspace either is one click that locks them out of it. Someone else who
 * manages the workspace, or an organization owner or admin, can still do it.
 */
export function personActions({
  member,
  workspaceId,
  canManageWorkspace,
  callerOrgRole,
  callerMemberId,
}: {
  member: OrganizationMember
  workspaceId: string | undefined
  canManageWorkspace: boolean
  /** The caller's organization role; undefined before the context answers. */
  callerOrgRole: string | undefined
  /** The caller's own organization membership, from the context. */
  callerMemberId: string | null | undefined
}): PersonActions {
  const none = { changeRole: false, remove: false, revoke: false }
  if (workspaceId === undefined) return none
  if (callerMemberId && callerMemberId === member.organization_member_id) {
    return none
  }
  if (member.status === "invited") {
    const isInvitedHere = (member.pending_workspaces ?? []).some(
      (one) => one.workspace_id === workspaceId,
    )
    const mayRevoke =
      callerOrgRole === "owner" ||
      (callerOrgRole === "admin" && member.role !== "owner")
    return {
      ...none,
      revoke: mayRevoke && isInvitedHere && Boolean(member.invitation_id),
    }
  }
  const isHere =
    member.status === "active" &&
    Boolean(member.user_id) &&
    (member.workspaces ?? []).some((one) => one.workspace_id === workspaceId)
  const mayChange =
    canManageWorkspace && isHere && !isManagementRole(member.role)
  return { changeRole: mayChange, remove: mayChange, revoke: false }
}
