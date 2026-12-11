import { describe, expect, it } from "vitest"

import {
  activeOwnerCount,
  asMembershipRole,
  asSettableStatus,
  canManage,
  canManageWorkspace,
  grantableRoleOptions,
  isContributorRole,
  isManagementRole,
  isOwner,
  MEMBERSHIP_ROLES,
  memberLabel,
  membershipChangeBlockedReason,
  restoreBlockedReason,
  SETTABLE_MEMBER_STATUSES,
} from "@/features/organization/roles"
import { organizationContext, organizationMember } from "@/tests/fixtures"

describe("tenancy roles", () => {
  it("treats owners and admins as managers and nobody else", () => {
    expect(canManage(organizationContext({ role: "owner" }))).toBe(true)
    expect(canManage(organizationContext({ role: "admin" }))).toBe(true)
    expect(canManage(organizationContext({ role: "member" }))).toBe(false)
    expect(canManage(organizationContext({ role: "viewer" }))).toBe(false)
    // A context that has not loaded is not a manager: the controls stay off
    // until the server has said what the caller is.
    expect(canManage(undefined)).toBe(false)
  })

  it("also lets a workspace's own owner or admin manage it, without an organization role", () => {
    const memberContext = organizationContext({ role: "member" })
    expect(canManageWorkspace(memberContext, "owner")).toBe(true)
    expect(canManageWorkspace(memberContext, "admin")).toBe(true)
    expect(canManageWorkspace(memberContext, "member")).toBe(false)
    expect(canManageWorkspace(memberContext, undefined)).toBe(false)
    // The organization arm still applies with no workspace role at all.
    expect(
      canManageWorkspace(organizationContext({ role: "owner" }), undefined),
    ).toBe(true)
  })

  it("reads a bare role as managing, contributing, or neither", () => {
    expect(MEMBERSHIP_ROLES.filter(isManagementRole)).toEqual([
      "owner",
      "admin",
    ])
    expect(MEMBERSHIP_ROLES.filter(isContributorRole)).toEqual([
      "owner",
      "admin",
      "member",
    ])
    expect(isManagementRole(undefined)).toBe(false)
    expect(isContributorRole(undefined)).toBe(false)
  })

  it("reserves ownership for the owner role", () => {
    expect(isOwner(organizationContext({ role: "owner" }))).toBe(true)
    expect(isOwner(organizationContext({ role: "admin" }))).toBe(false)
  })

  it("counts only active owners", () => {
    expect(
      activeOwnerCount([
        organizationMember({ role: "owner", status: "active" }),
        organizationMember({ role: "owner", status: "suspended" }),
        organizationMember({ role: "admin", status: "active" }),
      ]),
    ).toBe(1)
  })
})

describe("the published vocabularies", () => {
  it("offers only the statuses a membership may be given", () => {
    // "invited" is a status a membership may *hold* and not one it may be set
    // to: nothing in this edition creates or accepts an invitation, and the
    // gateway's update request refuses it, so a picker offering it would
    // advertise a dead state and answer 422 when someone picked it.
    expect(SETTABLE_MEMBER_STATUSES).toEqual(["active", "suspended"])
    expect(SETTABLE_MEMBER_STATUSES).not.toContain("invited")
  })

  it("narrows a picker's string back to the vocabulary, or to nothing", () => {
    expect(asMembershipRole("admin")).toBe("admin")
    expect(asMembershipRole("superadmin")).toBeUndefined()
    expect(asSettableStatus("suspended")).toBe("suspended")
    // Held, not settable: the guard is what keeps it out of a request body.
    expect(asSettableStatus("invited")).toBeUndefined()
  })

  it("keeps the four fixed roles, most privileged first", () => {
    expect(MEMBERSHIP_ROLES).toEqual(["owner", "admin", "member", "viewer"])
  })
})

describe("membershipChangeBlockedReason", () => {
  const owner = organizationMember({
    organization_member_id: "owner-membership",
    role: "owner",
  })
  const member = organizationMember({
    organization_member_id: "member-membership",
    role: "member",
  })

  it("refuses a caller who cannot manage the organization", () => {
    expect(
      membershipChangeBlockedReason({
        member,
        context: organizationContext({ role: "viewer" }),
        members: [owner, member],
      }),
    ).toMatch(/owners and admins/)
  })

  it("refuses an admin acting on an owner", () => {
    // Only an owner outranks an owner, which is what the server enforces.
    expect(
      membershipChangeBlockedReason({
        member: owner,
        context: organizationContext({ role: "admin" }),
        members: [owner, member],
      }),
    ).toMatch(/Only an owner/)
  })

  it("refuses the change that would leave no active owner", () => {
    expect(
      membershipChangeBlockedReason({
        member: owner,
        context: organizationContext({ role: "owner" }),
        members: [owner, member],
      }),
    ).toMatch(/last active owner/)
  })

  it("allows an owner to act on another owner once there are two", () => {
    const second = organizationMember({
      organization_member_id: "second-owner",
      role: "owner",
    })
    expect(
      membershipChangeBlockedReason({
        member: owner,
        context: organizationContext({ role: "owner" }),
        members: [owner, second],
      }),
    ).toBeUndefined()
  })

  it("refuses a row that has no membership behind it yet", () => {
    // An invitation is a roster row with no organization_member_id; the
    // endpoints that change a membership have nothing to address.
    expect(
      membershipChangeBlockedReason({
        member: organizationMember({
          organization_member_id: null,
          invitation_id: "pending",
          role: "member",
        }),
        context: organizationContext({ role: "owner" }),
        members: [owner],
      }),
    ).toMatch(/pending invitation/)
  })
})

describe("memberLabel", () => {
  it("prefers a name, then an address, then the identity", () => {
    expect(memberLabel(organizationMember({ full_name: "Ada" }))).toBe("Ada")
    expect(
      memberLabel(
        organizationMember({ full_name: null, email: "ada@example.com" }),
      ),
    ).toBe("ada@example.com")
    // The local operator has neither, and an opaque UUID is worse than a
    // short prefix of it.
    expect(
      memberLabel(
        organizationMember({
          full_name: null,
          email: null,
          user_id: "abcdef01-2345-6789-abcd-ef0123456789",
        }),
      ),
    ).toBe("Identity abcdef01")
  })
})

describe("restoreBlockedReason", () => {
  const removed = organizationMember({
    organization_member_id: "removed-membership",
    role: "member",
    status: "suspended",
    ended_reason: "removed_by_admin",
  })

  it("allows an owner to restore a membership they removed", () => {
    expect(
      restoreBlockedReason({
        member: removed,
        context: organizationContext({ role: "owner" }),
      }),
    ).toBeUndefined()
  })

  it("refuses a membership whose holder declined the invitation", () => {
    // The server's rule: a refusal by the holder is not an admin's to undo.
    expect(
      restoreBlockedReason({
        member: organizationMember({
          ...removed,
          ended_reason: "invitation_declined",
        }),
        context: organizationContext({ role: "owner" }),
      }),
    ).toMatch(/inviting them again/)
  })

  it("refuses a membership whose invitation was revoked", () => {
    expect(
      restoreBlockedReason({
        member: organizationMember({
          ...removed,
          ended_reason: "invitation_revoked",
        }),
        context: organizationContext({ role: "owner" }),
      }),
    ).toMatch(/inviting them again/)
  })

  it("refuses an invited membership, which its holder accepts", () => {
    expect(
      restoreBlockedReason({
        member: organizationMember({ ...removed, status: "invited" }),
        context: organizationContext({ role: "owner" }),
      }),
    ).toMatch(/theirs to answer/)
  })

  it("refuses a membership that is already in force", () => {
    expect(
      restoreBlockedReason({
        member: organizationMember({ ...removed, status: "active" }),
        context: organizationContext({ role: "owner" }),
      }),
    ).toMatch(/already in force/)
  })

  it("refuses a caller who cannot manage the organization", () => {
    expect(
      restoreBlockedReason({
        member: removed,
        context: organizationContext({ role: "viewer" }),
      }),
    ).toMatch(/owners and admins/)
  })
})

describe("grantableRoleOptions", () => {
  it("offers an owner every role, member first", () => {
    expect(grantableRoleOptions("owner").map((one) => one.value)).toEqual([
      "member",
      "viewer",
      "admin",
      "owner",
    ])
  })

  it("never offers an admin Owner, which the server refuses them", () => {
    expect(grantableRoleOptions("admin").map((one) => one.value)).toEqual([
      "member",
      "viewer",
      "admin",
    ])
  })

  it("offers a member or viewer nothing: they may not invite", () => {
    expect(grantableRoleOptions("member")).toEqual([])
    expect(grantableRoleOptions("viewer")).toEqual([])
    expect(grantableRoleOptions(undefined)).toEqual([])
  })
})

describe("the Members page's invitation", () => {
  it("offers only the roles the caller may give", async () => {
    // Pinned on the shared rule, which both invite forms read: the Members
    // page offered an admin Owner, which the server then refused.
    expect(
      grantableRoleOptions("admin").some((one) => one.value === "owner"),
    ).toBe(false)
    expect(grantableRoleOptions("admin").map((one) => one.label)).toEqual([
      "Member",
      "Viewer",
      "Admin",
    ])
  })
})
