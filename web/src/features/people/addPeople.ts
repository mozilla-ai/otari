/**
 * The rules of Add people, as pure functions: the workspace roles and what
 * each one means in a workspace, what is wrong with the addresses before
 * anything is sent, and what happens to each person once it is.
 */

import type {
  BulkInviteOrganizationMembersResult,
  MembershipRole,
  OrganizationMember,
  WorkspaceMemberRole,
} from "@/client"
import {
  isManagementRole,
  memberLabel,
  membershipLabel,
} from "@/features/organization/roles"
import { looksLikeAddress, splitRecipients } from "@/shared/helpers/addresses"

const WORKSPACE_ROLES: readonly WorkspaceMemberRole[] = [
  "member",
  "viewer",
  "admin",
  "owner",
]

/** What each role lets someone do in one workspace. */
const WORKSPACE_ROLE_DESCRIPTIONS: Readonly<
  Record<WorkspaceMemberRole, string>
> = {
  member:
    "Creates their own API keys here. Sees this workspace’s sessions and spend.",
  viewer:
    "Sees this workspace’s sessions and spend. Cannot create API keys here, unless they are an owner or admin of the organization.",
  admin:
    "Adds and removes people here, changes their roles, and sets this workspace’s limits and providers.",
  owner: "The same as an admin, in this workspace.",
}

/**
 * The workspace roles as picker options. Anyone who manages the workspace may
 * grant any of them: the server checks who manages it, not which role is given.
 */
export const WORKSPACE_ROLE_OPTIONS = WORKSPACE_ROLES.map((role) => ({
  value: role,
  label: membershipLabel(role),
  description: WORKSPACE_ROLE_DESCRIPTIONS[role],
}))

export function asWorkspaceRole(
  value: string,
): WorkspaceMemberRole | undefined {
  return WORKSPACE_ROLES.find((role) => role === value)
}

/**
 * The organization role someone new is invited with. Managing the organization
 * is granted on Members & roles, never as a side effect of a workspace role.
 */
export function invitationRoleFor(role: WorkspaceMemberRole): MembershipRole {
  return role === "viewer" ? "viewer" : "member"
}

/**
 * A member's role in one workspace: the one they hold, or the one their
 * invitation grants once they accept. Undefined when they are in neither. For
 * someone invited, the invitation wins: a placement left from an earlier
 * membership is replaced by the invitation's role when they accept.
 */
export function workspaceRoleOf(
  member: Pick<
    OrganizationMember,
    "status" | "workspaces" | "pending_workspaces"
  >,
  workspaceId: string,
): string | undefined {
  const held = (member.workspaces ?? []).find(
    (one) => one.workspace_id === workspaceId,
  )?.role
  const offered = (member.pending_workspaces ?? []).find(
    (one) => one.workspace_id === workspaceId,
  )?.role
  return member.status === "invited" ? (offered ?? held) : (held ?? offered)
}

/**
 * Whether someone is a member of a workspace as an owner or admin of the
 * organization alone, without having been added to it. The workspace's default
 * limit reaches only people who were added.
 */
export function isInheritedMember(
  member: Pick<OrganizationMember, "status" | "role" | "workspaces">,
  workspaceId: string,
): boolean {
  return (
    member.status === "active" &&
    isManagementRole(member.role) &&
    !(member.workspaces ?? []).some((one) => one.workspace_id === workspaceId)
  )
}

/** Whether someone is in a workspace: added, invited, or by inheritance. */
export function isInWorkspace(
  member: OrganizationMember,
  workspaceId: string,
): boolean {
  return (
    workspaceRoleOf(member, workspaceId) !== undefined ||
    isInheritedMember(member, workspaceId)
  )
}

/**
 * Where someone's organization role changes what their workspace role gives
 * them. Writes (API keys, the Playground) let an organization owner or admin
 * through before the workspace role is read, so a workspace Viewer who manages
 * the organization still creates keys; for anyone else the stricter of the two
 * roles wins, so an organization Viewer stays limited whatever their workspace
 * role. Managing a workspace asks only for the workspace role. A `short` form
 * for a list row, and a `sentence` for everywhere else. Undefined where the
 * workspace role is what they get.
 */
export function orgRoleNote(
  orgRole: string,
  workspaceRole: string | undefined,
): { short: string; sentence: string } | undefined {
  if (orgRole !== "viewer" || !workspaceRole || workspaceRole === "viewer") {
    return undefined
  }
  return workspaceRole === "member"
    ? {
        short: "Organization viewer, read-only",
        sentence:
          "They are a Viewer in the organization, so they are read-only here and cannot create API keys. Change their organization role on Members & roles.",
      }
    : {
        short: "Organization viewer, no API keys",
        sentence:
          "They are a Viewer in the organization, so they can manage this workspace but cannot create API keys. Change their organization role on Members & roles.",
      }
}

/**
 * What People shows in place of the workspace role for an organization owner
 * or admin, who is a member of every workspace and manages it whatever role
 * they were added with, or undefined for anyone else. A role they were added
 * with still exists; Edit member on Members & roles is where it changes.
 */
export function organizationManagerLabel(orgRole: string): string | undefined {
  return isManagementRole(orgRole) ? `Organization ${orgRole}` : undefined
}

/** What marks access that `isInheritedMember` finds, under or beside a role. */
export const INHERITED_ACCESS = "Via organization role"

/**
 * Whether an invited member's invitation has passed its expiry, at `now`
 * (milliseconds). The server lets an expired invitation be replaced with a
 * fresh one, while a live one blocks a second.
 */
export function invitationExpired(
  member: Pick<OrganizationMember, "status" | "invitation_expires_at">,
  now: number,
): boolean {
  if (member.status !== "invited" || !member.invitation_expires_at) {
    return false
  }
  return new Date(member.invitation_expires_at).getTime() <= now
}

/**
 * Every workspace name the roster mentions, by id: where each member is
 * placed, plus any the caller passes in (the ones they can open).
 */
export function workspaceNames(
  members: readonly OrganizationMember[],
  extra: readonly { workspace_id: string; name: string }[] = [],
): Map<string, string> {
  const names = new Map<string, string>()
  for (const member of members) {
    for (const place of member.workspaces ?? []) {
      names.set(place.workspace_id, place.workspace_name)
    }
  }
  for (const one of extra) names.set(one.workspace_id, one.name)
  return names
}

/** The active members who could be added to the workspace as they are. */
export function addableMembers(
  members: readonly OrganizationMember[],
  workspaceId: string,
): OrganizationMember[] {
  return members.filter(
    (member) =>
      member.status === "active" &&
      member.user_id &&
      !isInWorkspace(member, workspaceId),
  )
}

/**
 * What is wrong with the request, or undefined when it can be sent. Every
 * malformed address is named, so it is fixed before the round trip.
 */
export function addressProblem(
  addresses: readonly string[],
  pickedCount: number,
): string | undefined {
  if (addresses.length === 0 && pickedCount === 0) {
    return "Pick someone or enter at least one email address."
  }
  const bad = addresses.filter((address) => !looksLikeAddress(address))
  if (bad.length === 0) return undefined
  return bad.length === 1
    ? `${bad[0]} is not an email address. Correct it or take it out.`
    : `${bad.join(", ")} are not email addresses. Correct them or take them out.`
}

/**
 * What is wrong with text still in the field at submit: an address that is not
 * a chip yet, or a malformed one left over from a paste, which submitting would
 * leave out. Text that only finds someone is a search, and stays after a pick.
 */
export function unfinishedProblem(
  query: string,
  chosen: ReadonlySet<string>,
  candidates: readonly Pick<OrganizationMember, "email">[],
): string | undefined {
  const typed = query.trim()
  for (const piece of splitRecipients(typed)) {
    const key = piece.toLowerCase()
    if (chosen.has(key)) continue
    if (looksLikeAddress(piece)) {
      return piece === typed
        ? `“${piece}” is not added yet. Press Enter to add it, or clear it.`
        : `“${piece}” is not added yet. Enter it on its own, or clear the field.`
    }
    const isSearch = candidates.some((one) =>
      one.email?.toLowerCase().includes(key),
    )
    if (/[^@]@[^@]/.test(piece) && !isSearch) {
      return `“${piece}” is not an email address. Correct it or clear it.`
    }
  }
  return undefined
}

/** The primary's label: one person or none is "Add". */
export function addLabel(count: number): string {
  return count > 1 ? `Add ${count} people` : "Add"
}

/**
 * The primary's label for a plan: what submitting does, so a draft that
 * invites says so. Nothing to send reads as a plain "Add".
 */
export function submitLabel(plan: readonly Addition[]): string {
  const adds = plan.filter((step) => step.kind === "add").length
  const invites = plan.filter((step) => step.kind === "invite").length
  if (adds > 0 && invites > 0) return "Add and invite"
  if (invites > 0) return invites > 1 ? `Invite ${invites} people` : "Invite"
  return addLabel(adds)
}

/** How a chosen person reads before submit: one short word and its tone. */
export function entryStatus(
  step: Addition | undefined,
  isAddress: boolean,
): { word: string; tone: "muted" | "accent" | "warning" | "danger" } {
  if (isAddress === false && step === undefined) {
    return { word: "Not an email address", tone: "danger" }
  }
  switch (step?.kind) {
    case "add":
      return {
        word: "In the organization",
        tone: "muted",
      }
    case "invite":
      return step.expired
        ? { word: "New invitation", tone: "accent" }
        : { word: "To be invited", tone: "accent" }
    case "skip":
      return { word: RESULT_WORDS.here, tone: "warning" }
    default:
      return { word: "Cannot be added", tone: "danger" }
  }
}

/**
 * What the dialog says before submit about the people it will invite to the
 * organization: who, as what, to which workspace, and how they hear of it.
 * Undefined when nobody is invited.
 */
export function inviteNotice({
  plan,
  role,
  organizationName,
  workspaceName,
  isMailed,
}: {
  plan: readonly Addition[]
  role: WorkspaceMemberRole
  organizationName: string
  workspaceName: string
  /** Whether invitations reach an inbox on this deployment. */
  isMailed: boolean
}): string | undefined {
  const invited = plan.filter((step) => step.kind === "invite")
  if (invited.length === 0) return undefined
  const orgRole = membershipLabel(invitationRoleFor(role))
  const who =
    invited.length === 1
      ? `${invited[0].label} is not in ${organizationName} yet. They will be invited to the organization as ${withArticle(invitationRoleFor(role))}`
      : `${invited.length} people are not in ${organizationName} yet. They will be invited to the organization as ${orgRole}s`
  const how = isMailed
    ? invited.length === 1
      ? "They get an email to accept."
      : "Each gets an email to accept."
    : invited.length === 1
      ? "Nobody is emailed here, so you get a link to share with them."
      : "Nobody is emailed here, so you get a link to share with each of them."
  return `${who}, with access to ${workspaceName} only. ${how}`
}

/** What submitting does for one person. */
export type Addition =
  /** In the organization, not in the workspace: added straight away. */
  | { kind: "add"; label: string; userId: string; orgRole: string }
  /**
   * Not in the organization: invited to it, and to the workspace. `expired`
   * carries the organization role of an earlier invitation that lapsed, which
   * the new one replaces.
   */
  | { kind: "invite"; label: string; expired?: { orgRole: string } }
  /** Nothing to do, and the reason why. */
  | { kind: "skip"; label: string; detail: string }
  /** Something the caller cannot do. */
  | { kind: "refuse"; label: string; detail: string }

export const NEEDS_ORGANIZATION_MANAGER =
  "Not in the organization yet. An organization owner or admin has to invite them."

export const EXPIRED_NEEDS_ORGANIZATION_MANAGER =
  "Their invitation to the organization has expired. An organization owner or admin has to invite them again."

const PENDING_ELSEWHERE =
  "Has a pending invitation to the organization. Add them here once they accept it."

/**
 * Why someone with a live invitation to other workspaces cannot be added here:
 * those workspaces by name, or the plain sentence when any name is unknown.
 */
function pendingElsewhere(
  member: OrganizationMember,
  names: ReadonlyMap<string, string>,
): string {
  if (isManagementRole(member.role)) {
    return `Has a pending invitation as organization ${member.role}. They are in every workspace once they accept it.`
  }
  const ids = (member.pending_workspaces ?? []).map((one) => one.workspace_id)
  const named = ids.flatMap((id) => {
    const name = names.get(id)
    return name ? [name] : []
  })
  if (ids.length === 0 || named.length < ids.length) return PENDING_ELSEWHERE
  const list = new Intl.ListFormat("en-US", { type: "conjunction" }).format(
    named,
  )
  return `Has a pending invitation to ${list}, not this workspace. Add them here once they accept it.`
}

/**
 * What to do with each person: the members picked, then each address, matched
 * against the organization's roster without regard to case. Someone named
 * twice is planned once.
 */
export function planAdditions({
  addresses,
  pickedUserIds,
  members,
  workspaceId,
  canInvite,
  now,
  names = new Map(),
}: {
  addresses: readonly string[]
  pickedUserIds: readonly string[]
  members: readonly OrganizationMember[]
  workspaceId: string
  /** Whether the caller may invite people to the organization. */
  canInvite: boolean
  /** The time to judge an invitation's expiry by, in milliseconds. */
  now: number
  /** Workspace names by id, to say where a pending invitation leads. */
  names?: ReadonlyMap<string, string>
}): Addition[] {
  const byAddress = new Map(
    members
      .filter((member) => member.email)
      .map((member) => [(member.email ?? "").toLowerCase(), member]),
  )
  const byUser = new Map(
    members
      .filter((member) => member.user_id)
      .map((member) => [member.user_id ?? "", member]),
  )
  const planned = new Set<string>()
  const plan: Addition[] = []
  const planMember = (member: OrganizationMember, label: string) => {
    const key = member.organization_member_id ?? member.user_id ?? label
    if (planned.has(key)) return
    planned.add(key)
    const holds = (member.workspaces ?? []).some(
      (one) => one.workspace_id === workspaceId,
    )
    const isInvitedHere = (member.pending_workspaces ?? []).some(
      (one) => one.workspace_id === workspaceId,
    )
    if (member.status === "active" && holds) {
      plan.push({ kind: "skip", label, detail: "Already in this workspace." })
    } else if (isInheritedMember(member, workspaceId)) {
      plan.push({
        kind: "skip",
        label,
        detail: `Already in this workspace: an organization ${member.role} is a member of every one.`,
      })
    } else if (member.status === "active" && member.user_id) {
      plan.push({
        kind: "add",
        label,
        userId: member.user_id,
        orgRole: member.role,
      })
    } else if (invitationExpired(member, now)) {
      // The server replaces a lapsed invitation with a fresh one for this
      // workspace, so the address is invited again rather than refused.
      if (planned.has(label.toLowerCase())) return
      planned.add(label.toLowerCase())
      plan.push(
        canInvite
          ? { kind: "invite", label, expired: { orgRole: member.role } }
          : {
              kind: "refuse",
              label,
              detail: EXPIRED_NEEDS_ORGANIZATION_MANAGER,
            },
      )
    } else if (member.status === "invited" && isInvitedHere) {
      plan.push({
        kind: "skip",
        label,
        detail: "Already invited to this workspace.",
      })
    } else if (member.status === "invited") {
      plan.push({
        kind: "refuse",
        label,
        detail: pendingElsewhere(member, names),
      })
    } else {
      // An ended membership: inviting the address again restores it.
      planAddress(label)
    }
  }
  const planAddress = (address: string) => {
    if (planned.has(address.toLowerCase())) return
    planned.add(address.toLowerCase())
    plan.push(
      canInvite
        ? { kind: "invite", label: address }
        : {
            kind: "refuse",
            label: address,
            detail: NEEDS_ORGANIZATION_MANAGER,
          },
    )
  }
  for (const userId of pickedUserIds) {
    const member = byUser.get(userId)
    if (member) planMember(member, member.email ?? memberLabel(member))
  }
  for (const address of addresses) {
    const member = byAddress.get(address.toLowerCase())
    if (member) planMember(member, address)
    else planAddress(address)
  }
  return plan
}

/** One person on the result view. */
export interface AdditionResult {
  label: string
  status: "added" | "invited" | "here" | "failed"
  detail?: string
  /** An invitation link nobody was emailed, for the caller to share. */
  acceptLink?: string
}

export const RESULT_WORDS: Readonly<Record<AdditionResult["status"], string>> =
  {
    added: "Added",
    invited: "Invited",
    here: "Already here",
    failed: "Not added",
  }

/**
 * The plan's outcome, person by person, in the plan's order: each add by
 * whether its request settled, each invitation by the bulk call's answer for
 * its address, or by that call's error when the whole call failed.
 */
export function additionResults({
  plan,
  role,
  added,
  invited,
}: {
  plan: readonly Addition[]
  /** The workspace role they were added with. */
  role: string
  /** Each `add` in the plan, in order: undefined for done, or the error's text. */
  added: readonly (string | undefined)[]
  invited: BulkInviteOrganizationMembersResult | { error: string } | undefined
}): AdditionResult[] {
  let addIndex = 0
  return plan.map((step): AdditionResult => {
    switch (step.kind) {
      case "skip":
        return { label: step.label, status: "here", detail: step.detail }
      case "refuse":
        return { label: step.label, status: "failed", detail: step.detail }
      case "add": {
        const error = added[addIndex++]
        return error === undefined
          ? {
              label: step.label,
              status: "added",
              detail: orgRoleNote(step.orgRole, role)?.sentence,
            }
          : { label: step.label, status: "failed", detail: error }
      }
      default: {
        // An invitation.
        if (invited === undefined || "error" in invited) {
          return {
            label: step.label,
            status: "failed",
            detail: invited?.error ?? "The invitation was not sent.",
          }
        }
        const key = step.label.toLowerCase()
        const failure = invited.failed.find(
          (one) => one.email.toLowerCase() === key,
        )
        if (failure) {
          return { label: step.label, status: "failed", detail: failure.detail }
        }
        const done = invited.invited.find(
          (one) => one.email.toLowerCase() === key,
        )
        const delivery = done?.mail_sent
          ? "An invitation email is on its way."
          : done?.accept_link
            ? "Share this link with them."
            : done
              ? // Not emailed and no link to share, as Members & roles says it.
                `${done.mail_limited ? "Otari held the email back: this organization or this address has had its share of invitation emails for today." : "Otari did not send the email."} They will find the invitation once they sign in with that address.`
              : undefined
        return {
          label: step.label,
          status: "invited",
          detail:
            step.expired === undefined
              ? delivery
              : [
                  renewed(step.expired.orgRole, role, done?.mail_sent === true),
                  delivery,
                ]
                  .filter(Boolean)
                  .join(" "),
          acceptLink:
            done && !done.mail_sent
              ? (done.accept_link ?? undefined)
              : undefined,
        }
      }
    }
  })
}

/**
 * What a fresh invitation in place of an expired one says. The new invitation
 * sets their organization role afresh, so a different one is named.
 */
function renewed(
  earlierOrgRole: string,
  role: string,
  isMailed: boolean,
): string {
  // Only an emailed invitation was sent; otherwise there is one to share, or
  // one they find by signing in.
  const said = isMailed
    ? "Their earlier invitation had expired, so a new one was sent."
    : "Their earlier invitation had expired, so this is a new one."
  const workspaceRole = asWorkspaceRole(role)
  if (workspaceRole === undefined) return said
  const orgRole = invitationRoleFor(workspaceRole)
  return orgRole === earlierOrgRole
    ? said
    : `${said} They join the organization as ${withArticle(orgRole)}, not ${withArticle(earlierOrgRole)}.`
}

function withArticle(role: string): string {
  const label = membershipLabel(role)
  return /^[AEIOU]/.test(label) ? `an ${label}` : `a ${label}`
}

/**
 * The result view's title. Someone already here is not a failure, so only the
 * people who could not be added count against it.
 */
export function resultTitle(
  results: readonly AdditionResult[],
  workspaceName: string,
): string {
  const done = results.filter(
    (one) => one.status === "added" || one.status === "invited",
  ).length
  const failed = results.filter((one) => one.status === "failed").length
  if (failed > 0) return `${done} of ${done + failed} added to ${workspaceName}`
  if (done === 0) {
    return results.length === 1
      ? `Already in ${workspaceName}`
      : `Everyone is already in ${workspaceName}`
  }
  return `Added to ${workspaceName}`
}
