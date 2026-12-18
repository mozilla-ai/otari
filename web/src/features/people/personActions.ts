import type { OrganizationMember } from "@/client"
import { isManagementRole } from "@/features/organization/roles"

interface PersonActions {
  /** Change the role they hold in the workspace. */
  changeRole: boolean
  /** Take them out of the workspace; they stay in the organization. */
  remove: boolean
}

/**
 * What the caller may do to a person on a workspace's People list. Someone in
 * the workspace has their workspace role changed or is removed from it, by
 * anyone who manages the workspace. Their organization role and membership are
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
  callerMemberId,
}: {
  member: OrganizationMember
  workspaceId: string | undefined
  canManageWorkspace: boolean
  /** The caller's own organization membership, from the context. */
  callerMemberId: string | null | undefined
}): PersonActions {
  const none = { changeRole: false, remove: false }
  if (workspaceId === undefined) return none
  if (callerMemberId && callerMemberId === member.organization_member_id) {
    return none
  }
  const isHere =
    member.status === "active" &&
    Boolean(member.user_id) &&
    (member.workspaces ?? []).some((one) => one.workspace_id === workspaceId)
  const mayChange =
    canManageWorkspace && isHere && !isManagementRole(member.role)
  return { changeRole: mayChange, remove: mayChange }
}
