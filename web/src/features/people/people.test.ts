import { describe, expect, it } from "vitest"
import type { ApiKey, OrganizationMember, UsageGroupRow } from "@/client"
import {
  activeKeysOf,
  type MonthRecord,
  personRows,
  rosterLimits,
} from "@/features/people/people"
import { NO_LIMITS } from "@/features/spend/limits"
import type { SpendRow } from "@/features/spend/useSpend"
import { apiKey, organizationMember } from "@/tests/fixtures"

const PLATFORM = "ws-platform"
const MOBILE = "ws-mobile"

function member(
  id: string,
  overrides: Partial<OrganizationMember> = {},
): OrganizationMember {
  return organizationMember({
    organization_member_id: `om-${id}`,
    user_id: `login-${id}`,
    attribution_user_id: `user-${id}`,
    email: `${id}@example.com`,
    full_name: id.charAt(0).toUpperCase() + id.slice(1),
    role: "member",
    status: "active",
    created_at: "2026-11-01T00:00:00Z",
    workspaces: [
      {
        workspace_id: PLATFORM,
        workspace_name: "Platform",
        workspace_member_id: `wm-${id}`,
        role: "member",
      },
    ],
    ...overrides,
  })
}

/** A row of Home's People cut, keyed as `useSpend` keys a member's row. */
function spendRow(id: string, cost: number, tokens = 0): SpendRow {
  return {
    id: `person:om-${id}`,
    filterKey: `user-${id}`,
    name: id,
    cost,
    requests: 1,
    hasUsageGroup: true,
    tokens,
    limits: NO_LIMITS,
    target: null,
  }
}

function usage(key: string, requests: number): UsageGroupRow {
  return { key, label: key, cost: 0, requests, tokens: 0, is_other: false }
}

function key(owner: string | null, isActive = true): ApiKey {
  return apiKey({
    id: `${owner}-${isActive}`,
    user_id: owner,
    is_active: isActive,
  })
}

const NOW = Date.parse("2026-11-17T12:00:00Z")

const EMPTY: MonthRecord = {
  now: NOW,
  spendRows: [],
  refusalsByUser: [],
  keys: [],
}

describe("personRows", () => {
  it("takes spend and tokens from Home's row for the same membership", () => {
    const [row] = personRows([member("wei")], {
      ...EMPTY,
      // Home's row for another membership is not theirs, even one recorded
      // under the same spender id (a shared service identity, say).
      spendRows: [
        { ...spendRow("liam", 99, 1), filterKey: "user-wei" },
        spendRow("wei", 13.16, 52_000),
      ],
    })
    expect(row).toMatchObject({ spend: 13.16, tokens: 52_000 })
    expect(row?.spendRow?.id).toBe("person:om-wei")
  })

  it("counts refusals and sessions by the id requests are recorded under", () => {
    const [row] = personRows([member("wei")], {
      ...EMPTY,
      refusalsByUser: [usage("user-wei", 3), usage("login-wei", 9)],
      sessionCounts: new Map([
        ["user-wei", 2],
        ["login-wei", 1],
      ]),
    })
    expect(row).toMatchObject({ refusals: 3, sessions: 2 })
  })

  it("counts a person's active keys under either id, and not revoked ones", () => {
    const [row] = personRows([member("hana")], {
      ...EMPTY,
      keys: [
        key("user-hana"),
        key("login-hana"),
        key("user-hana", false),
        key("user-wei"),
        key(null),
      ],
    })
    expect(row?.apiKeys).toBe(2)
  })

  it("does not count a key past its expiry as active", () => {
    const expired = apiKey({
      id: "miao",
      user_id: "user-hana",
      is_active: true,
      expires_at: "2026-11-16T23:00:00Z",
    })
    const [row] = personRows([member("hana")], {
      ...EMPTY,
      keys: [key("user-hana"), expired],
    })
    expect(row?.apiKeys).toBe(1)
    expect(
      activeKeysOf([key("user-hana"), expired], member("hana"), NOW),
    ).toHaveLength(1)
  })

  it("marks only the columns whose read failed, and keeps the rest", () => {
    const [row] = personRows([member("max")], {
      ...EMPTY,
      spendRows: [spendRow("max", 4.5, 9_000)],
      refusalsByUser: [{ key: "user-max", requests: 3 } as UsageGroupRow],
      unread: { spend: true },
    })
    expect(row?.unread).toEqual({
      spend: true,
      sessions: false,
      refusals: false,
      keys: false,
    })
    expect(row?.refusals).toBe(3)
  })

  it("leaves the spend of someone folded into Home's Other row unknown, not zero", () => {
    const [ana, wei] = personRows([member("ana"), member("wei")], {
      ...EMPTY,
      spendRows: [
        spendRow("ana", 9),
        { ...spendRow("wei", 0), isFolded: true },
      ],
    })
    expect(ana?.name).toBe("Ana")
    expect(ana?.unread.spend).toBe(false)
    expect(wei?.name).toBe("Wei")
    expect(wei?.unread.spend).toBe(true)
    // Only the spend columns: their other reads stand.
    expect(wei?.unread.sessions).toBe(false)
  })

  it("leaves another person's key count unknown to someone who reads only their own", () => {
    const rows = personRows([member("max"), member("hana")], {
      ...EMPTY,
      keys: [key("user-max")],
      keyReaderMemberIds: new Set(["om-max"]),
    })
    expect(rows.map((row) => [row.name, row.apiKeys])).toEqual([
      ["Hana", undefined],
      ["Max", 1],
    ])
  })

  it("lists only the people placed in the workspace asked for", () => {
    const placed = (id: string, workspaceId: string) =>
      member(id, {
        workspaces: [
          {
            workspace_id: workspaceId,
            workspace_name: workspaceId,
            workspace_member_id: `wm-${id}`,
            role: "member",
          },
        ],
      })
    const everyone = [
      placed("wei", PLATFORM),
      placed("hana", MOBILE),
      member("liam", { workspaces: [] }),
      member("zoe", {
        workspaces: [
          ...(placed("zoe", PLATFORM).workspaces ?? []),
          ...(placed("zoe", MOBILE).workspaces ?? []),
        ],
      }),
    ]
    const names = (workspaceId?: string) =>
      personRows(everyone, { ...EMPTY, workspaceId })
        .map((row) => row.name)
        .sort()
    expect(names(PLATFORM)).toEqual(["Wei", "Zoe"])
    expect(names(MOBILE)).toEqual(["Hana", "Zoe"])
    expect(names("ws-empty")).toEqual([])
    expect(names()).toEqual(["Hana", "Liam", "Wei", "Zoe"])
  })

  it.each(["owner", "admin"])(
    "shows a workspace manager the usage of an organization %s in that workspace",
    (role) => {
      const ada = member("ada", { role, workspaces: [] })
      const rows = personRows([ada], {
        ...EMPTY,
        workspaceId: MOBILE,
        managedWorkspaceIds: new Set([MOBILE]),
      })
      expect(
        rows.map((row) => [row.name, row.workspaceRole, row.isOutsideView]),
      ).toEqual([["Ada", undefined, false]])
      expect(
        personRows([{ ...ada, status: "invited" }], {
          ...EMPTY,
          workspaceId: MOBILE,
        }),
      ).toEqual([])
    },
  )

  it("keeps a teammate private when the roster has a zero row but no managed activity", () => {
    const hana = member("hana", {
      workspaces: [
        {
          workspace_id: MOBILE,
          workspace_name: "Mobile",
          workspace_member_id: "wm-hana",
          role: "member",
        },
      ],
    })
    const rows = personRows([hana, member("wei")], {
      ...EMPTY,
      spendRows: [
        { ...spendRow("hana", 0), requests: 0, hasUsageGroup: false },
        spendRow("wei", 1),
      ],
      sessionCounts: new Map([["user-hana", 0]]),
      managedWorkspaceIds: new Set([PLATFORM]),
    })
    expect(rows.map((row) => [row.name, row.isOutsideView])).toEqual([
      ["Wei", false],
      ["Hana", true],
    ])
    expect(rows[1]).toMatchObject({
      spend: 0,
      tokens: 0,
      sessions: 0,
      spendRow: undefined,
    })
  })

  it.each([
    { spendRows: [spendRow("hana", 0, 9)] },
    { spendRows: [{ ...spendRow("hana", 0), requests: 0 }] },
    { sessionCounts: new Map([["user-hana", 1]]) },
    { refusalsByUser: [usage("user-hana", 2)] },
  ])(
    "keeps activity from a managed workspace after a person leaves it (%#)",
    (history) => {
      const [row] = personRows([member("hana")], {
        ...EMPTY,
        ...history,
        managedWorkspaceIds: new Set([MOBILE]),
      })
      expect(row?.isOutsideView).toBe(false)
    },
  )

  it("shows a member only their own usage in a shared workspace", () => {
    const rows = personRows([member("hana"), member("wei")], {
      ...EMPTY,
      ownMembershipId: "om-wei",
      managedWorkspaceIds: new Set(),
      spendRows: [spendRow("hana", 20), spendRow("wei", 1)],
      sessionCounts: new Map([["user-hana", 3]]),
      refusalsByUser: [usage("user-hana", 4)],
    })
    expect(rows[0]).toMatchObject({
      name: "Wei",
      isOutsideView: false,
      spend: 1,
    })
    expect(rows[1]).toMatchObject({
      name: "Hana",
      isOutsideView: true,
      spendRow: undefined,
      sessions: 0,
      refusals: 0,
    })
  })

  it("counts an invitation to one of the caller's workspaces as inside their view", () => {
    const invited = (name: string, workspaceId: string) =>
      member(name, {
        status: "invited",
        workspaces: [],
        pending_workspaces: [{ workspace_id: workspaceId, role: "member" }],
      })
    const rows = personRows([invited("li", PLATFORM), invited("mo", MOBILE)], {
      ...EMPTY,
      managedWorkspaceIds: new Set([PLATFORM]),
    })
    expect(rows.map((row) => [row.name, row.isOutsideView])).toEqual([
      ["Li", false],
      ["Mo", true],
    ])
  })

  it("keeps active and invited people, invitations last, and drops the rest", () => {
    const rows = personRows(
      [
        member("ana", {
          status: "invited",
          organization_member_id: null,
          invitation_id: "inv-ana",
          user_id: null,
          attribution_user_id: null,
        }),
        member("gone", { status: "suspended" }),
        member("wei"),
        member("zainab"),
      ],
      {
        ...EMPTY,
        spendRows: [spendRow("zainab", 24.42), spendRow("wei", 13.16)],
      },
    )
    expect(rows.map((row) => [row.id, row.isInvited])).toEqual([
      ["om-zainab", false],
      ["om-wei", false],
      ["inv-ana", true],
    ])
  })
})

describe("rosterLimits", () => {
  it("lists the amount on the person in each team the roster gives, by team", () => {
    const placed = member("ethan", {
      workspaces: [
        {
          workspace_id: PLATFORM,
          workspace_name: "Platform",
          workspace_member_id: "wm-1",
          role: "member",
          ceiling: { id: "c-1", budget_id: "b-1", max_budget: 40 },
        },
        {
          workspace_id: "ws-data",
          workspace_name: "Data",
          workspace_member_id: "wm-2",
          role: "member",
          ceiling: { id: "c-2", budget_id: "b-2", max_budget: 25 },
        },
        {
          workspace_id: MOBILE,
          workspace_name: "Mobile",
          workspace_member_id: "wm-3",
          role: "member",
          ceiling: null,
        },
      ],
    })
    expect(rosterLimits(placed)).toEqual([
      { workspaceId: "ws-data", team: "Data", amount: 25 },
      { workspaceId: PLATFORM, team: "Platform", amount: 40 },
    ])
  })

  it("is empty for someone with no limit anywhere", () => {
    expect(rosterLimits(member("wei"))).toEqual([])
  })

  it("keeps a $0 limit, which refuses every request", () => {
    const blocked = member("ethan", {
      workspaces: [
        {
          workspace_id: PLATFORM,
          workspace_name: "Platform",
          workspace_member_id: "wm-1",
          role: "member",
          ceiling: { id: "c-1", budget_id: "b-1", max_budget: 0 },
        },
        {
          workspace_id: MOBILE,
          workspace_name: "Mobile",
          workspace_member_id: "wm-2",
          role: "member",
          ceiling: { id: "c-2", budget_id: "b-2", max_budget: null },
        },
      ],
    })
    expect(rosterLimits(blocked)).toEqual([
      { workspaceId: PLATFORM, team: "Platform", amount: 0 },
    ])
  })
})

describe("an invitation's expiry", () => {
  const invited = member("li", {
    status: "invited",
    workspaces: [],
    invitation_id: "inv-li",
    invitation_expires_at: "2026-11-18T00:00:00Z",
    pending_workspaces: [{ workspace_id: PLATFORM, role: "member" }],
  })

  it("is judged when the roster was read, not by the month's clock", () => {
    // The page opened before the invitation lapsed; the roster was read after.
    const [row] = personRows([invited], {
      ...EMPTY,
      rosterReadAt: Date.parse("2026-11-18T06:00:00Z"),
    })
    expect(row.isInvitationExpired).toBe(true)
    expect(personRows([invited], EMPTY)[0].isInvitationExpired).toBe(false)
  })
})
