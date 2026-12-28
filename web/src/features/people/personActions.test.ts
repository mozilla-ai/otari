import { describe, expect, it } from "vitest"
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

describe("personActions", () => {
  it("lets a workspace manager change the role of and remove a member", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: true,
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: true, remove: true })
  })

  it("offers nothing on the caller's own row, so they cannot lock themselves out", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: true,
        callerMemberId: placed.organization_member_id,
      }),
    ).toEqual({ changeRole: false, remove: false })
  })

  describe("on an organization owner's or admin's row", () => {
    const as = (role: string) =>
      personActions({
        member: { ...placed, role },
        workspaceId: WS,
        canManageWorkspace: true,
        callerMemberId: "someone-else",
      })

    it("offers neither, since they are in the workspace by that role", () => {
      for (const target of ["owner", "admin"]) {
        expect(as(target)).toEqual({ changeRole: false, remove: false })
      }
    })
  })

  it("offers nothing to someone who does not manage the workspace", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: WS,
        canManageWorkspace: false,
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false })
  })

  it("offers nothing for a workspace the member is not in", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: "ws-other",
        canManageWorkspace: true,
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false })
  })

  it("offers nothing with no workspace selected", () => {
    expect(
      personActions({
        member: placed,
        workspaceId: undefined,
        canManageWorkspace: true,
        callerMemberId: "someone-else",
      }),
    ).toEqual({ changeRole: false, remove: false })
  })
})
