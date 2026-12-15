import { describe, expect, it } from "vitest"
import type { OrganizationMember } from "@/client"
import { personActions } from "@/features/people/personActions"
import { organizationMember } from "@/tests/fixtures"

const WS = "ws-prod"

const placed = organizationMember({
  organization_member_id: "om-wei",
  user_id: "user-wei",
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
        canManageOrganization: false,
      }),
    ).toEqual({ changeRole: true, remove: true, revoke: false })
  })

  it("offers nothing to someone who does not manage the workspace", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: false,
        canManageOrganization: false,
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("offers nothing for a workspace the member is not in", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: "ws-other",
        canManageWorkspace: true,
        canManageOrganization: true,
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("offers nothing with no workspace selected", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: undefined,
        canManageWorkspace: true,
        canManageOrganization: true,
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: false })
  })

  it("lets only an organization manager revoke an invitation to this workspace", () => {
    expect(
      personActions({
        member: invited(),
        workspaceId: WS,
        canManageWorkspace: true,
        canManageOrganization: true,
      }),
    ).toEqual({ changeRole: false, remove: false, revoke: true })
    expect(
      personActions({
        member: invited(),
        workspaceId: WS,
        canManageWorkspace: true,
        canManageOrganization: false,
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
        canManageOrganization: true,
      }).revoke,
    ).toBe(false)
  })
})
