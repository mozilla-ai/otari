// @vitest-environment jsdom
import { describe, expect, it } from "vitest"
import {
  hasActiveKey,
  type MemberAttentionInput,
  type MemberAttentionKey,
  type MemberLimit,
  memberAttention,
  memberLimit,
  memberLimitFigure,
  memberLimitLine,
  memberLimitNote,
  ownReadState,
} from "@/features/home/memberHomeModel"
import { ownSpendCeiling } from "@/tests/fixtures"

const PLATFORM = "ws-platform"
const DATA = "ws-data"
const DAY = 86_400_000
// Noon, so a day either side stays on its calendar day in any time zone.
const NOW = new Date(2026, 10, 11, 12).getTime()

/** Wei, a member of Platform and Data. */
const WEI = {
  organization_member_id: "om-wei",
  workspaces: [PLATFORM, DATA].map((workspaceId) => ({
    workspace_id: workspaceId,
    workspace_member_id: `wm-${workspaceId}`,
    workspace_name: workspaceId,
    role: "member",
    ceiling: null,
  })),
}

const onWei = ownSpendCeiling({ id: "c-own", scope_id: "om-wei" })
const inPlatform = (overrides = {}) =>
  ownSpendCeiling({
    id: "c-platform",
    scope_type: "workspace_member",
    scope_id: `wm-${PLATFORM}`,
    budget_id: "b-default",
    max_budget: 100,
    current_spend: 5,
    ...overrides,
  })
const DEFAULT = { budget_id: "b-default", provider_key_id: null }

const limitOf = (
  ceilings: ReturnType<typeof ownSpendCeiling>[],
  defaults = [DEFAULT],
) =>
  memberLimit({
    ceilings,
    member: WEI,
    workspaceId: PLATFORM,
    defaults,
    now: NOW,
  })

describe("memberLimit", () => {
  it("is none when nothing is set on the caller", () => {
    expect(limitOf([])).toEqual({ kind: "none" })
  })

  it("reads a limit set on the caller alone", () => {
    const limit = limitOf([onWei])
    expect(limit).toMatchObject({
      kind: "set",
      count: 1,
      isEveryone: false,
      limit: { max: 40, spent: 10, per: "a week" },
    })
  })

  it("names the workspace's limit for each person as everyone's", () => {
    expect(limitOf([inPlatform()])).toMatchObject({
      kind: "set",
      isEveryone: true,
      limit: { max: 100 },
    })
    // The same figure on a budget of the caller's own is theirs alone.
    expect(limitOf([inPlatform({ budget_id: "b-mine" })])).toMatchObject({
      isEveryone: false,
    })
  })

  it("is the tightest of several, counting each", () => {
    // $10 of $40 is closer to its cap than $5 of $100.
    expect(limitOf([inPlatform(), onWei])).toMatchObject({
      kind: "set",
      count: 2,
      limit: { ceiling: { id: "c-own" } },
    })
  })

  it("leaves out a limit in another workspace, and one on a single provider", () => {
    expect(
      limitOf([
        inPlatform({ scope_id: `wm-${DATA}` }),
        ownSpendCeiling({ provider_key_id: "openai", scope_id: "om-wei" }),
      ]),
    ).toEqual({ kind: "none" })
  })

  it("reads a period that ended as spent nothing yet", () => {
    const ended = ownSpendCeiling({
      scope_id: "om-wei",
      period_end: new Date(NOW - DAY).toISOString(),
      current_spend: 40,
      request_limit: 10,
      current_requests: 10,
    })
    expect(limitOf([ended])).toMatchObject({
      limit: { spent: 0 },
      isUsedUp: false,
    })
  })

  it("reads a cap on requests alone as a limit, not none", () => {
    const requests = ownSpendCeiling({
      scope_id: "om-wei",
      max_budget: null,
      request_limit: 100,
      current_requests: 58,
      reserved_requests: 2,
    })
    const limit = limitOf([requests])
    expect(limit).toMatchObject({
      kind: "capped",
      cap: { unit: "requests", max: 100, used: 60 },
      isUsedUp: false,
      period: "this week",
    })
    expect(memberLimitFigure(limit)).toBe("100 requests")
    expect(memberLimitLine(limit)).toBe("40 left this week")
    expect(memberLimitNote(limit, "Platform")).toBe(
      "Set on you by an owner or admin.",
    )
  })

  it("reads a cap on tokens alone, and says when it is used up", () => {
    const tokens = (current_tokens: number) =>
      ownSpendCeiling({
        scope_id: "om-wei",
        max_budget: null,
        token_limit: 2_000_000,
        current_tokens,
        reset_alignment: "calendar_day",
      })
    const fresh = limitOf([tokens(500_000)])
    expect(memberLimitFigure(fresh)).toBe("2M tokens")
    expect(memberLimitLine(fresh)).toBe("1.5M left today")
    const spent = limitOf([tokens(2_000_000)])
    expect(spent).toMatchObject({ kind: "capped", isUsedUp: true })
    expect(memberLimitLine(spent)).toBe("Used up today")
  })

  it("is used up when a request cap is reached, though dollars are left", () => {
    const limit = limitOf([
      ownSpendCeiling({
        scope_id: "om-wei",
        max_budget: 40,
        current_spend: 10,
        request_limit: 50,
        current_requests: 50,
      }),
    ])
    expect(limit).toMatchObject({ kind: "set", isUsedUp: true })
    expect(memberLimitFigure(limit)).toBe("$40.00")
    expect(memberLimitLine(limit)).toBe("Used up this week")
  })

  it("is used up by another ceiling's cap, in that ceiling's period", () => {
    const daily = inPlatform({
      max_budget: null,
      request_limit: 20,
      current_requests: 20,
      reset_alignment: "calendar_day",
    })
    const limit = limitOf([onWei, daily])
    expect(limit).toMatchObject({
      kind: "set",
      count: 2,
      limit: { ceiling: { id: "c-own" } },
      isUsedUp: true,
    })
    expect(memberLimitLine(limit)).toBe("Used up today")
  })

  it("counts reserved spend against what is left", () => {
    const limit = limitOf([
      ownSpendCeiling({
        scope_id: "om-wei",
        max_budget: 40,
        current_spend: 10,
        reserved_spend: 5,
      }),
    ])
    expect(memberLimitLine(limit)).toBe("$25.00 left this week")
    const held = limitOf([
      ownSpendCeiling({
        scope_id: "om-wei",
        max_budget: 40,
        current_spend: 30,
        reserved_spend: 10,
      }),
    ])
    expect(memberLimitLine(held)).toBe("Used up this week")
  })

  it("names the calendar only for a calendar reset", () => {
    const over = (overrides: Partial<ReturnType<typeof ownSpendCeiling>>) =>
      memberLimitLine(
        limitOf([
          ownSpendCeiling({
            scope_id: "om-wei",
            max_budget: 40,
            current_spend: 12.5,
            ...overrides,
          }),
        ]),
      )
    expect(over({ reset_alignment: "calendar_day" })).toBe("$27.50 left today")
    expect(over({ reset_alignment: "calendar_month" })).toBe(
      "$27.50 left this month",
    )
    // A rolling window starts from its first request, whatever its length.
    for (const seconds of [3_600, 86_400, 7 * 86_400]) {
      expect(
        over({ reset_alignment: null, budget_duration_sec: seconds }),
      ).toBe("$27.50 left this period")
    }
    expect(over({ reset_alignment: null, budget_duration_sec: null })).toBe(
      "$27.50 left",
    )
  })
})

describe("the words under a member's limit", () => {
  const set = (
    max: number,
    more: Partial<Extract<MemberLimit, { kind: "set" }>> = {},
  ): MemberLimit => ({
    kind: "set",
    count: 1,
    isEveryone: false,
    isUsedUp: false,
    period: "this week",
    limit: {
      ceiling: { ...onWei, current_spend: 12.5 },
      max,
      spent: 12.5,
      per: "a week",
    },
    ...more,
  })

  it("says what is left now, or that it is used up", () => {
    expect(memberLimitLine(set(40))).toBe("$27.50 left this week")
    expect(memberLimitLine(set(40, { period: "" }))).toBe("$27.50 left")
    expect(memberLimitLine(set(40, { isUsedUp: true }))).toBe(
      "Used up this week",
    )
    expect(memberLimitLine(set(0, { isUsedUp: true }))).toBe(
      "Nothing may be spent",
    )
    expect(memberLimitLine({ kind: "none" })).toBe("None set on you")
    expect(memberLimitFigure({ kind: "none" })).toBe("None")
  })

  it("says who set it, and how many there are when several are", () => {
    expect(memberLimitNote(set(40), "Platform")).toBe(
      "Set on you by an owner or admin.",
    )
    expect(
      memberLimitNote(set(40, { isEveryone: true, count: 2 }), "Platform"),
    ).toBe("The tightest of 2 limits on you.")
    expect(memberLimitNote(set(40, { isEveryone: true }), "Platform")).toBe(
      "The limit for each person added to Platform.",
    )
    expect(memberLimitNote({ kind: "none" }, "Platform")).toBe(undefined)
  })
})

const key = (overrides: Partial<MemberAttentionKey>): MemberAttentionKey => ({
  id: "k-1",
  key_name: "nightly",
  key_suffix: "abcd",
  expires_at: null,
  is_active: true,
  disabled_reason: null,
  ...overrides,
})

const input = (
  overrides: Partial<MemberAttentionInput> = {},
): MemberAttentionInput => ({
  now: NOW,
  userId: "u-max",
  states: { refusals: "ready", failures: "ready", keys: "ready" },
  refused: 0,
  day: { requests: 7, errors: [{ errorClass: "client_error", requests: 1 }] },
  keys: [key({})],
  ...overrides,
})

describe("memberAttention", () => {
  it("is quiet when nothing qualifies, and a caller's own 400 is not a failure", () => {
    const result = memberAttention(
      input({
        day: {
          requests: 40,
          errors: [{ errorClass: "client_error", requests: 6 }],
        },
      }),
    )
    expect(result.items).toEqual([])
    expect(result.quiet).toBe(
      "Nothing needs you right now. None of your requests was refused in the last 24 hours, and none of your keys expires this week.",
    )
  })

  it("waits for every source before it says anything", () => {
    const result = memberAttention(
      input({
        states: { refusals: "loading", failures: "ready", keys: "ready" },
      }),
    )
    expect(result.isLoading).toBe(true)
    expect(result.quiet).toBeUndefined()
  })

  it("names a source it could not read rather than calling the list quiet", () => {
    const result = memberAttention(
      input({
        states: { refusals: "ready", failures: "failed", keys: "ready" },
      }),
    )
    expect(result.quiet).toBeUndefined()
    expect(result.notChecked).toEqual([
      "Failures could not be checked, so this list may be incomplete.",
    ])
  })

  it("counts the caller's refusals, opening Requests on their errors", () => {
    const one = memberAttention(input({ refused: 1 })).items[0]
    expect(one?.text).toBe(
      "1 of your requests was refused in the last 24 hours.",
    )
    expect(one?.action).toEqual({
      label: "See the refusals",
      to: "/requests",
      search: { status_code: "403", range: "24h", user_id: "u-max" },
    })
    expect(memberAttention(input({ refused: 3 })).items[0]?.text).toBe(
      "3 of your requests were refused in the last 24 hours.",
    )
  })

  it("counts failures past the owner's thresholds only", () => {
    const below = memberAttention(
      input({
        day: {
          requests: 100,
          errors: [{ errorClass: "provider_error", requests: 4 }],
        },
      }),
    )
    expect(below.items).toEqual([])
    const past = memberAttention(
      input({
        day: {
          requests: 40,
          errors: [{ errorClass: "provider_error", requests: 6 }],
        },
      }),
    ).items[0]
    expect(past?.text).toBe(
      "15.0% of your requests failed in the last 24 hours.",
    )
    expect(past?.isUrgent).toBe(true)
  })

  it("says when an own key expires this week, in calendar days", () => {
    const text = (at: number) =>
      memberAttention(
        input({ keys: [key({ expires_at: new Date(at).toISOString() })] }),
      ).items[0]?.text
    expect(text(NOW + 2 * 3_600_000)).toBe("Your key nightly expires today.")
    expect(text(NOW + DAY)).toBe("Your key nightly expires tomorrow.")
    expect(text(NOW + 3 * DAY)).toBe("Your key nightly expires in 3 days.")
    expect(text(NOW + 8 * DAY)).toBeUndefined()
  })

  it("says when an own key expired this past week, and opens expired keys", () => {
    const item = memberAttention(
      input({
        keys: [key({ expires_at: new Date(NOW - 2 * DAY).toISOString() })],
      }),
    ).items[0]
    expect(item?.text).toBe("Your key nightly expired on Nov 9.")
    expect(item?.action.search).toEqual({ state: "expired" })
    expect(
      memberAttention(
        input({
          keys: [key({ expires_at: new Date(NOW - 9 * DAY).toISOString() })],
        }),
      ).items,
    ).toEqual([])
  })

  it("says an operator switched a key off, once, whatever its expiry", () => {
    const items = memberAttention(
      input({
        keys: [
          key({
            key_name: null,
            disabled_reason: "operator",
            is_active: false,
            expires_at: new Date(NOW - DAY).toISOString(),
          }),
        ],
      }),
    ).items
    expect(items.map((one) => one.text)).toEqual([
      "Your key ending abcd was disabled by an operator.",
    ])
  })

  it("says a revoked key was revoked, not switched off", () => {
    const items = memberAttention(
      input({
        keys: [
          key({ key_name: null, disabled_reason: "revoked", is_active: false }),
        ],
      }),
    ).items
    expect(items.map((one) => one.text)).toEqual([
      "Your key ending abcd was revoked.",
    ])
  })

  it("puts what stops requests now before what is coming", () => {
    const items = memberAttention(
      input({
        keys: [
          key({ id: "soon", expires_at: new Date(NOW + DAY).toISOString() }),
        ],
        refused: 2,
      }),
    ).items
    expect(items.map((one) => one.id)).toEqual(["refused", "key-expiring:soon"])
  })
})

describe("ownReadState", () => {
  // A read of the caller's own requests is off until their id is known, so
  // React Query reports it as pending with no data, however long that lasts.
  const off = { data: undefined, isError: false }

  it("fails with the roster rather than waiting on a read that is never asked", () => {
    expect(
      ownReadState(
        { userId: undefined, isPending: false, isFailed: true },
        off,
      ),
    ).toBe("failed")
    const band = memberAttention({
      now: NOW,
      userId: undefined,
      states: {
        refusals: ownReadState(
          { userId: undefined, isPending: false, isFailed: true },
          off,
        ),
        failures: ownReadState(
          { userId: undefined, isPending: false, isFailed: true },
          off,
        ),
        keys: "ready",
      },
      refused: 0,
      day: { requests: 0, errors: [] },
      keys: [],
    })
    expect(band.isLoading).toBe(false)
    expect(band.notChecked).toEqual([
      "Refusals could not be checked, so this list may be incomplete.",
      "Failures could not be checked, so this list may be incomplete.",
    ])
  })

  it("answers for a caller with no billing id: nothing is filed under them", () => {
    expect(
      ownReadState(
        { userId: undefined, isPending: false, isFailed: false },
        off,
      ),
    ).toBe("ready")
  })

  it("waits while the id resolves, then reads the query", () => {
    expect(
      ownReadState(
        { userId: undefined, isPending: true, isFailed: false },
        off,
      ),
    ).toBe("loading")
    const me = { userId: "u1", isPending: false, isFailed: false }
    expect(ownReadState(me, off)).toBe("loading")
    expect(ownReadState(me, { data: undefined, isError: true })).toBe("failed")
    expect(ownReadState(me, { data: {}, isError: false })).toBe("ready")
  })
})

describe("hasActiveKey", () => {
  const key = (over: { is_active?: boolean; expires_at?: string | null }) => ({
    is_active: true,
    expires_at: null,
    ...over,
  })

  it("counts a key with no expiry, or one still ahead", () => {
    expect(hasActiveKey([key({})], NOW)).toBe(true)
    expect(
      hasActiveKey(
        [key({ expires_at: new Date(NOW + 1000).toISOString() })],
        NOW,
      ),
    ).toBe(true)
  })

  it("does not count a disabled key or one past its expiry", () => {
    expect(hasActiveKey([key({ is_active: false })], NOW)).toBe(false)
    expect(
      hasActiveKey(
        [key({ expires_at: new Date(NOW - 1000).toISOString() })],
        NOW,
      ),
    ).toBe(false)
  })
})
