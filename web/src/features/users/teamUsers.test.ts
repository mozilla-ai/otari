import { describe, expect, it } from "vitest"

import { organizationMember } from "@/tests/fixtures"
import { teamUsers } from "./teamUsers"

const alice = organizationMember({
  user_id: "alice-user",
  attribution_user_id: "alice",
})
const bob = organizationMember({
  organization_member_id: "om-bob",
  user_id: "bob-user",
  attribution_user_id: "bob",
})

describe("teamUsers", () => {
  it("is not a team with one member", () => {
    const users = teamUsers([alice], false)
    expect(users).toMatchObject({ isResolved: true, isTeam: false })
  })

  it("is a team with two active members", () => {
    expect(teamUsers([alice, bob], false).isTeam).toBe(true)
  })

  it("does not count an invitation or a removed member", () => {
    const invited = { ...bob, status: "invited" }
    const suspended = { ...bob, status: "suspended" }
    expect(teamUsers([alice, invited], false).isTeam).toBe(false)
    expect(teamUsers([alice, suspended], false).isTeam).toBe(false)
  })

  it("is unresolved until the roster answers or fails", () => {
    expect(teamUsers(undefined, false).isResolved).toBe(false)
    expect(teamUsers(undefined, false).isTeam).toBe(false)
  })

  it("keeps the surfaces when the roster cannot be read", () => {
    expect(teamUsers(undefined, true)).toMatchObject({
      isResolved: true,
      isTeam: true,
    })
  })

  it("finds someone outside the members, by either of their ids", () => {
    const users = teamUsers([alice], false)
    expect(users.hasOthers(["alice", "alice-user", null, undefined])).toBe(
      false,
    )
    expect(users.hasOthers(["alice", "gone-user"])).toBe(true)
  })
})
