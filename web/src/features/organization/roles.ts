/**
 * The fixed roles and statuses the tenancy surface is written in.
 *
 * Fixed roles are the settled OSS line (`MANAGEMENT_ROLES` in
 * `src/gateway/models/tenancy.py`): four roles, of which two manage. Anything
 * finer-grained is overlay depth, so these lists are deliberately literal rather
 * than fetched, and the server refuses a role it does not know either way.
 *
 * The predicates below are the client half of gates the server already enforces.
 * They exist so a control that would always be refused is disabled rather than
 * offered, never to decide who may do what.
 *
 * `canManage` is deliberately **narrower** than the server, in the safe
 * direction. The server also lets an active owner or admin of one workspace
 * manage that workspace, and the organization pages have no selected workspace
 * to ask about. Use `canManageWorkspace` on the workspace-scoped pages.
 *
 * Superuser status is deployment authority, not an organization or workspace
 * role, and the server ignores it for tenant-scoped access.
 * No predicate here should check it.
 */

import type {
  MembershipRole,
  OrganizationContext,
  OrganizationMember,
} from "@/client"
import type { EndedReason } from "@/shared/api/organizations"

/** Every role an organization or workspace membership can carry, most privileged first. */
export const MEMBERSHIP_ROLES: readonly MembershipRole[] = [
  "owner",
  "admin",
  "member",
  "viewer",
]

/**
 * Narrow a picker's string back to the vocabulary the gateway publishes.
 *
 * A `<select>` hands back a bare string, and the request types are unions now,
 * so something has to bridge the two. A guard rather than a cast: the options
 * come from the constants above today, and a value that is not in them is a bug
 * worth dropping the write for rather than sending and having refused.
 */
export function asMembershipRole(value: string): MembershipRole | undefined {
  return MEMBERSHIP_ROLES.find((role) => role === value)
}

/** A vocabulary value as it is shown: "owner" is a wire value, "Owner" is a label. */
export function membershipLabel(value: string): string {
  return value.charAt(0).toUpperCase() + value.slice(1)
}

/** `MEMBERSHIP_ROLES` as role picker options. */
export const MEMBERSHIP_ROLE_OPTIONS = MEMBERSHIP_ROLES.map((role) => ({
  value: role,
  label: membershipLabel(role),
}))

/** What each role may do, as a role picker says it under the role. */
export const MEMBERSHIP_ROLE_DESCRIPTIONS: Readonly<
  Record<MembershipRole, string>
> = {
  member:
    "Creates their own API keys. Sees their workspace’s sessions and spend.",
  viewer: "Sees their workspace’s sessions and spend. Cannot create API keys.",
  admin:
    "A member of every workspace. Manages people, limits, providers and billing.",
  owner: "Everything an admin can do, and can make other people owners.",
}

/** The order a picker of roles to give lists them in: the default first. */
const GRANT_ORDER: readonly MembershipRole[] = [
  "member",
  "viewer",
  "admin",
  "owner",
]

/**
 * The roles a caller holding `callerRole` may give someone, as picker options.
 * The server lets only an owner grant the owner role (an admin is refused
 * "Only organization owners can grant the owner role"), and anyone who does
 * not manage the organization may give none.
 */
export function grantableRoleOptions(callerRole: string | undefined): readonly {
  value: MembershipRole
  label: string
  description: string
}[] {
  if (callerRole !== "owner" && callerRole !== "admin") return []
  return GRANT_ORDER.filter(
    (role) => callerRole === "owner" || role !== "owner",
  ).map((role) => ({
    value: role,
    label: membershipLabel(role),
    description: MEMBERSHIP_ROLE_DESCRIPTIONS[role],
  }))
}

/** The roles that may manage an organization or a workspace. */
const MANAGEMENT_ROLES: readonly string[] = ["owner", "admin"]

/** Whether `role`, in an organization or a workspace, manages it. */
export function isManagementRole(role: string | undefined): boolean {
  return role !== undefined && MANAGEMENT_ROLES.includes(role)
}

/**
 * Whether giving someone holding `from` the role `to` raises them to managing
 * the organization, or from admin to owner: the changes that reach every
 * workspace, so a picker asks before making them.
 */
export function isPromotionToManager(
  from: string,
  to: MembershipRole,
): boolean {
  const rank = (role: string) =>
    (MEMBERSHIP_ROLES as readonly string[]).indexOf(role)
  return isManagementRole(to) && rank(to) < rank(from)
}

/**
 * Whether giving someone holding `from` the role `to` takes away managing the
 * organization, and with it every workspace they were not added to by name.
 */
export function isDemotionFromManager(
  from: string,
  to: MembershipRole,
): boolean {
  return isManagementRole(from) && !isManagementRole(to)
}

const NAMES = new Intl.ListFormat("en-US", { type: "conjunction" })

/** "Design, Research, and Sales". */
export const listNames = (names: readonly string[]) => NAMES.format(names)

/** Whether the caller's standing in their organization lets them manage it. */
export function canManage(context: OrganizationContext | undefined): boolean {
  return context !== undefined && MANAGEMENT_ROLES.includes(context.role)
}

/**
 * Whether the caller may manage a specific workspace: `canManage`'s
 * organization arm, or an active owner/admin of that workspace itself.
 *
 * `workspaceRole` is the caller's own role in the selected workspace (e.g.
 * `useSelectedWorkspace().selected?.role`), not a roster entry. See the
 * module docstring for why that is enough on its own, with no extra request.
 */
export function canManageWorkspace(
  context: OrganizationContext | undefined,
  workspaceRole: string | undefined,
): boolean {
  return (
    canManage(context) ||
    (workspaceRole !== undefined && MANAGEMENT_ROLES.includes(workspaceRole))
  )
}

/** Whether the caller owns their organization, which is what deleting it takes. */
export function isOwner(context: OrganizationContext | undefined): boolean {
  return context?.role === "owner"
}

/** The active owners of an organization, which is what the last-owner rules count. */
export function activeOwnerCount(
  members: readonly OrganizationMember[],
): number {
  return members.filter(
    (member) => member.role === "owner" && member.status === "active",
  ).length
}

/** The rules that need the one row, so a caller holding no member list can ask them. */
function rowChangeBlockedReason({
  member,
  context,
}: {
  member: OrganizationMember
  context: OrganizationContext | undefined
}): string | undefined {
  if (!canManage(context)) {
    return "Only organization owners and admins can change memberships."
  }
  if (!member.organization_member_id) {
    return "This row is a pending invitation, which has no membership to change yet."
  }
  if (member.role === "owner" && !isOwner(context)) {
    return "Only an owner can change another owner's membership."
  }
  return undefined
}

/**
 * Why a membership change would be refused, or undefined if it would be allowed.
 *
 * The two rules are the server's (`_validate_membership_update` in
 * `organization_service.py`): only an owner outranks an owner, and the last
 * active owner cannot be demoted or deactivated, which would leave the
 * organization with nobody able to manage or delete it. Stated here as a
 * sentence so the disabled control says why rather than just refusing.
 */
export function membershipChangeBlockedReason({
  member,
  context,
  members,
}: {
  member: OrganizationMember
  context: OrganizationContext | undefined
  members: readonly OrganizationMember[]
}): string | undefined {
  const blocked = rowChangeBlockedReason({ member, context })
  if (blocked) {
    return blocked
  }
  if (
    member.role === "owner" &&
    member.status === "active" &&
    activeOwnerCount(members) <= 1
  ) {
    return "This is the last active owner. Promote someone else first."
  }
  return undefined
}

/**
 * The words the member page shows for each way a membership ends: the word that
 * names it, the sentence on a row, and what its tab says when it holds nobody.
 *
 * Keyed by the reason, so a reason added to the wire is a compile error here rather
 * than a tab nobody can reach and rows no manager ever sees. Declaration order is
 * the order the tabs appear in, the one an admin can act on first.
 */
export const ENDED_REASONS: Record<
  EndedReason,
  { label: string; caption: string; empty: string }
> = {
  removed_by_admin: {
    label: "Removed",
    caption: "Removed by an owner or admin",
    empty: "Nobody has been removed.",
  },
  invitation_declined: {
    label: "Declined",
    caption: "They declined the invitation",
    empty: "Nobody has declined an invitation.",
  },
  invitation_revoked: {
    label: "Revoked",
    caption: "Their invitation was revoked",
    empty: "No invitation has been revoked.",
  },
}

/**
 * Why restoring a membership would be refused, or undefined if it
 * would be allowed.
 *
 * The rules are the server's (`restore_active_organization_member_for_user`):
 * only a removal by an owner or admin is theirs to undo, and an invited
 * membership is its holder's to accept. Stated here as a sentence so the
 * disabled control says why rather than just refusing.
 */
export function restoreBlockedReason(input: {
  member: OrganizationMember
  context: OrganizationContext | undefined
}): string | undefined {
  const blocked = rowChangeBlockedReason(input)
  if (blocked) {
    return blocked
  }
  const { member } = input
  if (member.status === "active") {
    return "They are still in the organization."
  }
  if (member.status === "invited") {
    return "This member has an invitation to accept, which is theirs to answer."
  }
  if (member.ended_reason !== "removed_by_admin") {
    return "No owner or admin removed this member, so inviting them again is the way back."
  }
  return undefined
}

/**
 * The key a roster row is listed under: its own membership id, falling back to
 * the identity or the address a pending invitation names, since that row has no
 * membership yet.
 */
export function memberRowKey(member: OrganizationMember): string {
  return (
    member.organization_member_id ??
    member.invitation_id ??
    member.user_id ??
    member.email ??
    "unknown"
  )
}

/** How a member is named on screen: their name, then their email, then their id. */
export function memberLabel(member: OrganizationMember): string {
  return (
    member.full_name ??
    member.email ??
    // A local operator identity has neither: it is a label, not a sign-in
    // address (M4: "local identities have no email").
    (member.user_id
      ? `Identity ${member.user_id.slice(0, 8)}`
      : "Unknown member")
  )
}

/** The roles that may change a workspace's resources; everything but viewer. */
const CONTRIBUTOR_ROLES: readonly string[] = ["owner", "admin", "member"]

/** Whether `role`, in an organization or a workspace, may change its own resources there. */
export function isContributorRole(role: string | undefined): boolean {
  return role !== undefined && CONTRIBUTOR_ROLES.includes(role)
}

/**
 * Whether the caller may change their own resources in a workspace, such as
 * minting a key there: `canManage`'s organization arm, or viewer in neither the
 * organization nor the workspace. The more restrictive role wins, as
 * `OrganizationService.require_workspace_contributor_access` does on the server.
 */
export function canContributeToWorkspace(
  context: OrganizationContext | undefined,
  workspaceRole: string | undefined,
): boolean {
  if (canManage(context)) return true
  if (context === undefined || !CONTRIBUTOR_ROLES.includes(context.role)) {
    return false
  }
  return (
    workspaceRole === undefined || CONTRIBUTOR_ROLES.includes(workspaceRole)
  )
}
