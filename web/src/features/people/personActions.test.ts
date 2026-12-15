import { describe, expect, it } from "vitest"
import type { OrganizationMember } from "@/client"
import { personActions } from "@/features/people/personActions"
import { organizationMember } from "@/tests/fixtures"

const WS = "ws-prod"

const placed = organizationMember({
  organization_member_id: "om-wei",
  user_id: "user-wei",
  role: "member",
  status: "active",
  workspaces: [
    {
      workspace_id: WS,
      workspace_name: "Prod",
      workspace_member_id: "wm-wei",
      role: "member",
    },
  ],
})

function invited(
  overrides: Partial<OrganizationMember> = {},
): OrganizationMember {
  return organizationMember({
    organization_member_id: "om-ana",
    user_id: "user-ana",
    role: "member",
    status: "invited",
    invitation_id: "inv-ana",
    pending_workspaces: [{ workspace_id: WS, role: "admin" }],
    ...overrides,
  })
}

describe("personActions", () => {
  it("lets a workspace manager change the role of and remove a member", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "member",
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: true, remove: true, revoke: false })
  })

  it("offers nothing on the caller's own row, so they cannot lock themselves out", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "owner",
        callerMemberId: placed.organization_member_id,
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  describe("on an organization owner's or admin's row", () => {
    const as = (role: string, callerOrgRole: string) =>
      personActions({
        member: { ...placed, role },
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole,
        callerMemberId: "someone-else",
      })

    it("never offers the workspace role, which Edit member changes", () => {
      for (const target of ["owner", "admin"]) {
        for (const caller of ["owner", "admin", "member"]) {
          expect(as(target, caller).changeRole).toBe(false)
        }
      }
    })

    it("offers removal only to someone who outranks them in the organization", () => {
      expect(as("admin", "member").remove).toBe(false)
      expect(as("admin", "admin").remove).toBe(true)
      expect(as("admin", "owner").remove).toBe(true)
      expect(as("owner", "member").remove).toBe(false)
      expect(as("owner", "admin").remove).toBe(false)
      expect(as("owner", "owner").remove).toBe(true)
    })
  })

  it("offers nothing to someone who does not manage the workspace", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: false,
        callerOrgRole: "member",
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("offers nothing for a workspace the member is not in", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: "ws-other",
        canManageWorkspace: true,
        callerOrgRole: "admin",
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("offers nothing with no workspace selected", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: undefined,
        canManageWorkspace: true,
        callerOrgRole: "admin",
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("lets only an organization manager revoke an invitation to this workspace", () => {
    expect(
      personActions({
        member: invited(),
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "admin",
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: true })
    expect(
      personActions({
        member: invited(),
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "member",
        callerMemberId: "someone-else",
      }).revoke,
    ).toBe(false)
  })

  it("does not revoke an invitation that names another workspace", () => {
    expect(
      personActions({
        member: invited({
          pending_workspaces: [{ workspace_id: "ws-other", role: "member" }],
        }),
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "admin",
        callerMemberId: "someone-else",
      }).revoke,
    ).toBe(false)
  })

  it("leaves an invitation that grants organization Owner to an owner", () => {
    const ownerInvite = invited({ role: "owner" })
    const revokeBy = (callerOrgRole: string) =>
      personActions({
        member: ownerInvite,
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole,
        callerMemberId: "someone-else",
      }).revoke
    expect(revokeBy("owner")).toBe(true)
    expect(revokeBy("admin")).toBe(false)
    // Below organization Owner, an admin still may.
    expect(
      personActions({
        member: invited({ role: "member" }),
        workspaceId: WS,
        canManageWorkspace: true,
        callerOrgRole: "admin",
        callerMemberId: "someone-else",
      }).revoke,
    ).toBe(true)
  })
})
