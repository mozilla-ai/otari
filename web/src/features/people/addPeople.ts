/**
 * The rules of Add people, as pure functions: the workspace roles and what
 * each one means in a workspace, what is wrong with the addresses before
 * anything is sent, and what happens to each person once it is.
 */

import type {
  BulkInvitations,
  MembershipRole,
  OrganizationInvitation,
  OrganizationMember,
  WorkspaceMemberRole,
} from "@/client"
import {
  isManagementRole,
  memberLabel,
  membershipLabel,
} from "@/features/organization/roles"
import { MAX_ADDRESSES } from "@/shared/api/organizations"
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
  member: "Creates their own API keys here. Sees their own sessions and spend.",
  viewer:
    "Sees their own sessions and spend. Cannot create API keys here, unless they are an owner or admin of the organization.",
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

/** A member's role in one workspace, or undefined when they were not added to it. */
export function workspaceRoleOf(
  member: Pick<OrganizationMember, "workspaces">,
  workspaceId: string,
): string | undefined {
  return (member.workspaces ?? []).find(
    (one) => one.workspace_id === workspaceId,
  )?.role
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

/** Whether someone is in a workspace: added, or by inheritance. */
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
  if (addresses.length > MAX_ADDRESSES) {
    return `Enter at most ${MAX_ADDRESSES} addresses at once.`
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
      return { word: "In the organization", tone: "muted" }
    case "checking":
      return { word: "Checking", tone: "muted" }
    case "invite":
      return step.replaces
        ? { word: "Invitation expired", tone: "warning" }
        : { word: "To be invited", tone: "accent" }
    case "skip":
      return step.invitation
        ? { word: "Already invited", tone: "warning" }
        : { word: RESULT_WORDS.here, tone: "warning" }
    default:
      if (step?.kind === "refuse" && step.detail === NOT_CHECKED) {
        return { word: "Not checked", tone: "danger" }
      }
      if (step?.invitation?.state === "expired") {
        return { word: "Invitation expired", tone: "danger" }
      }
      return step?.invitation
        ? { word: "Invited elsewhere", tone: "danger" }
        : { word: "Cannot be added", tone: "danger" }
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
   * Not in the organization: invited to it, and to the workspace. `replaces` is
   * an expired invitation to the same address, which the new one deletes.
   */
  | { kind: "invite"; label: string; replaces?: OrganizationInvitation }
  /** Nothing to do, and the reason why. */
  | {
      kind: "skip"
      label: string
      detail: string
      invitation?: OrganizationInvitation
    }
  /** Something the caller cannot do. */
  | {
      kind: "refuse"
      label: string
      detail: string
      invitation?: OrganizationInvitation
    }
  /** An address whose invitations are still being looked up. */
  | { kind: "checking"; label: string }

export const NEEDS_ORGANIZATION_MANAGER =
  "Not in the organization yet. An organization owner or admin has to invite them."

export const EXPIRED_NEEDS_ORGANIZATION_MANAGER =
  "Their invitation to this workspace has expired. An organization owner or admin has to invite them again."

export const NOT_CHECKED =
  "Their invitations could not be checked, so nothing is sent to them. Try again."

const ACTS_FOR_THEM =
  "An organization owner or admin can send it again or cancel it."

/** What an address's invitations were looked up for, and what was found. */
export interface InvitationLookup {
  /** The addresses the answer covers, lowercased. */
  addresses: ReadonlySet<string>
  invitations: readonly OrganizationInvitation[]
  /** The lookup failed, so an address it does not cover cannot be checked. */
  isFailed?: boolean
}

const listFormat = new Intl.ListFormat("en-US", { type: "conjunction" })

/**
 * What an invitation offers, in words: the organization role, and each
 * workspace with its role. A workspace whose name is unknown is counted.
 */
export function offerWords(
  invitation: Pick<OrganizationInvitation, "role" | "workspaces">,
  names: ReadonlyMap<string, string>,
): string {
  const role = `${withArticle(invitation.role)} of the organization`
  if (isManagementRole(invitation.role)) {
    return `${role}, which is in every workspace`
  }
  if (invitation.workspaces.length === 0) return `${role}, with no workspace`
  const named = invitation.workspaces.flatMap((one) => {
    const name = names.get(one.workspace_id)
    return name ? [`${name} as ${withArticle(one.role)}`] : []
  })
  const unnamed = invitation.workspaces.length - named.length
  const places = [
    ...named,
    ...(unnamed === 0
      ? []
      : [
          unnamed === 1 ? "one other workspace" : `${unnamed} other workspaces`,
        ]),
  ]
  return `${role}, with ${listFormat.format(places)}`
}

/** Whether an invitation brings someone into this workspace when accepted. */
function bringsInto(
  invitation: OrganizationInvitation,
  workspaceId: string,
): boolean {
  return (
    isManagementRole(invitation.role) ||
    invitation.workspaces.some((one) => one.workspace_id === workspaceId)
  )
}

/**
 * Why an expired invitation is about to be replaced, said before anything is
 * sent: what the old one offered beside what the new one will, so a role never
 * changes without the caller reading it.
 */
export function replacementNote({
  replaces,
  role,
  workspaceId,
  workspaceName,
  names,
  isSent = false,
}: {
  replaces: OrganizationInvitation
  role: WorkspaceMemberRole
  workspaceId: string
  workspaceName: string
  names: ReadonlyMap<string, string>
  /** Said after the new invitation went out, rather than before. */
  isSent?: boolean
}): string {
  const next = offerWords(
    {
      role: invitationRoleFor(role),
      workspaces: [{ workspace_id: workspaceId, role }],
    },
    new Map([...names, [workspaceId, workspaceName]]),
  )
  return isSent
    ? `Their expired invitation offered ${offerWords(replaces, names)}. This one offers ${next} only.`
    : `Their invitation expired. It offered ${offerWords(replaces, names)}. Inviting them replaces it with ${next} only.`
}

/**
 * What to do with each person: the members picked, then each address, matched
 * against the organization's roster and its invitations without regard to
 * case. Someone named twice is planned once.
 */
export function planAdditions({
  addresses,
  pickedUserIds,
  members,
  invitations,
  workspaceId,
  canInvite,
  names = new Map(),
}: {
  addresses: readonly string[]
  pickedUserIds: readonly string[]
  members: readonly OrganizationMember[]
  /** The invitations to the addresses, as far as the lookup has answered. */
  invitations: InvitationLookup
  workspaceId: string
  /** Whether the caller may invite people to the organization. */
  canInvite: boolean
  /** Workspace names by id, to say where an invitation leads. */
  names?: ReadonlyMap<string, string>
}): Addition[] {
  const byAddress = new Map(
    members
      .filter((member) => member.email && member.status === "active")
      .map((member) => [(member.email ?? "").toLowerCase(), member]),
  )
  const byUser = new Map(
    members
      .filter((member) => member.user_id && member.status === "active")
      .map((member) => [member.user_id ?? "", member]),
  )
  const invitedAt = new Map(
    invitations.invitations.map((one) => [one.email.toLowerCase(), one]),
  )
  const planned = new Set<string>()
  const plan: Addition[] = []
  const planMember = (member: OrganizationMember, label: string) => {
    const key = member.organization_member_id ?? member.user_id ?? label
    if (planned.has(key)) return
    planned.add(key)
    if (workspaceRoleOf(member, workspaceId) !== undefined) {
      plan.push({ kind: "skip", label, detail: "Already in this workspace." })
    } else if (isInheritedMember(member, workspaceId)) {
      plan.push({
        kind: "skip",
        label,
        detail: `Already in this workspace: an organization ${member.role} is a member of every one.`,
      })
    } else if (member.user_id) {
      plan.push({
        kind: "add",
        label,
        userId: member.user_id,
        orgRole: member.role,
      })
    }
  }
  const planAddress = (address: string) => {
    const key = address.toLowerCase()
    if (planned.has(key)) return
    planned.add(key)
    if (!invitations.addresses.has(key)) {
      plan.push(
        invitations.isFailed
          ? { kind: "refuse", label: address, detail: NOT_CHECKED }
          : { kind: "checking", label: address },
      )
      return
    }
    const invitation = invitedAt.get(key)
    if (invitation === undefined) {
      plan.push(
        canInvite
          ? { kind: "invite", label: address }
          : {
              kind: "refuse",
              label: address,
              detail: NEEDS_ORGANIZATION_MANAGER,
            },
      )
    } else if (invitation.state === "expired") {
      plan.push(
        canInvite
          ? { kind: "invite", label: address, replaces: invitation }
          : {
              kind: "refuse",
              label: address,
              detail: EXPIRED_NEEDS_ORGANIZATION_MANAGER,
              invitation,
            },
      )
    } else if (bringsInto(invitation, workspaceId)) {
      plan.push({
        kind: "skip",
        label: address,
        detail: `Already invited, as ${offerWords(invitation, names)}.${canInvite ? "" : ` ${ACTS_FOR_THEM}`}`,
        invitation,
      })
    } else {
      plan.push({
        kind: "refuse",
        label: address,
        detail: `Already invited, as ${offerWords(invitation, names)}. Add them here once they accept, or cancel it and invite them again.`,
        invitation,
      })
    }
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
  workspaceId,
  workspaceName,
  names,
}: {
  plan: readonly Addition[]
  /** The workspace role they were added with. */
  role: WorkspaceMemberRole
  /** Each `add` in the plan, in order: undefined for done, or the error's text. */
  added: readonly (string | undefined)[]
  invited: BulkInvitations | { error: string } | undefined
  workspaceId: string
  workspaceName: string
  names: ReadonlyMap<string, string>
}): AdditionResult[] {
  let addIndex = 0
  return plan.map((step): AdditionResult => {
    switch (step.kind) {
      case "skip":
        return { label: step.label, status: "here", detail: step.detail }
      case "refuse":
        return { label: step.label, status: "failed", detail: step.detail }
      case "checking":
        return {
          label: step.label,
          status: "failed",
          detail: "Their invitations were not checked, so nothing was sent.",
        }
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
        const refusal = invited.refused.find(
          (one) => one.email.toLowerCase() === key,
        )
        if (refusal) {
          return { label: step.label, status: "failed", detail: refusal.detail }
        }
        const done = invited.issued.find(
          (one) => one.email.toLowerCase() === key,
        )
        // A link comes back only where nobody can deliver it, so its absence
        // means the deployment sends the invitation itself.
        const delivery = done?.accept_link
          ? "Share this link with them."
          : done
            ? "An invitation email is on its way."
            : undefined
        return {
          label: step.label,
          status: "invited",
          detail: [
            step.replaces
              ? replacementNote({
                  replaces: step.replaces,
                  role,
                  workspaceId,
                  workspaceName,
                  names,
                  isSent: true,
                })
              : undefined,
            delivery,
          ]
            .filter(Boolean)
            .join(" "),
          acceptLink: done?.accept_link ?? undefined,
        }
      }
    }
  })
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
