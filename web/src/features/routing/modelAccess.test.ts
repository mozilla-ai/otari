import { describe, expect, it } from "vitest"

import {
  accessImpact,
  accessRows,
  accessUpdate,
  declaredCandidates,
  reachablePolicies,
} from "./modelAccess"
import { draftFromSpec } from "./policyDraft"

const DRAFT = draftFromSpec({
  select: [
    { when: { budget_used_pct: { gte: 80 } }, target: "openai:gpt-5-nano" },
    { default: "openai:gpt-5" },
  ],
  on_failure: ["anthropic:claude-haiku-4-5", "openai:gpt-5"],
})

describe("declaredCandidates", () => {
  it("lists each model once, in plan order, under the role that first names it", () => {
    expect(declaredCandidates(DRAFT)).toEqual([
      { selector: "openai:gpt-5", role: "Main model" },
      { selector: "openai:gpt-5-nano", role: "Budget tier-down" },
      { selector: "anthropic:claude-haiku-4-5", role: "Backup 1" },
    ])
  })

  it("lists a routed pool's models and its default", () => {
    const routed = draftFromSpec({
      select: [
        {
          router: "weighted",
          candidates: ["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
          weights: { "openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30 },
        },
        { default: "openai:gpt-5" },
      ],
    })
    expect(declaredCandidates(routed).map((one) => one.selector)).toEqual([
      "openai:gpt-5",
      "anthropic:claude-sonnet-4-5",
    ])
  })

  it("skips a model not yet chosen", () => {
    expect(
      declaredCandidates({ ...DRAFT, backups: [""], tierDowns: [] }),
    ).toEqual([{ selector: "openai:gpt-5", role: "Main model" }])
  })
})

describe("accessRows", () => {
  it("treats a model the gateway stored nothing for as open to direct calls", () => {
    const rows = accessRows("fast", DRAFT, [])
    expect(rows.every((row) => row.stored === "direct")).toBe(true)
  })

  it("groups equivalent candidate names into one control", () => {
    const target = "openai:gpt-5"
    const alternate = "openai/gpt-5"
    const rows = accessRows(
      "fast",
      { ...DRAFT, target, backups: [alternate], tierDowns: [] },
      [target, alternate].map((selector) => ({
        selector,
        access: "direct",
        allowed_policies: [],
        canonical_selector: target,
      })),
    )
    expect(rows.map((row) => row.selector)).toEqual([target])
    expect(accessUpdate(rows, { [target]: "policy_only" })).toEqual({
      models: [{ selector: target, access: "policy_only" }],
    })
  })

  it("keeps a reserved model the policy stopped naming, and drops an open one", () => {
    const rows = accessRows("fast", DRAFT, [
      {
        selector: "openai:gpt-4o",
        access: "policy_only",
        allowed_policies: [],
      },
      { selector: "openai:gpt-4", access: "direct", allowed_policies: [] },
    ])
    expect(rows.map((row) => row.selector)).toContain("openai:gpt-4o")
    expect(rows.map((row) => row.selector)).not.toContain("openai:gpt-4")
    expect(rows.find((row) => row.selector === "openai:gpt-4o")?.role).toBe("")
  })

  it("lists the other policies that may reach a model, not this one", () => {
    const [main] = accessRows("fast", DRAFT, [
      {
        selector: "openai:gpt-5",
        access: "policy_only",
        allowed_policies: ["cheap", "fast"],
      },
    ])
    expect(main.others).toEqual(["cheap"])
    expect(reachablePolicies("fast", main)).toEqual(["fast", "cheap"])
  })

  it("does not count a policy that no longer names the model as a way in", () => {
    const [orphan] = accessRows(
      "fast",
      { ...DRAFT, backups: [], tierDowns: [], target: "x" },
      [
        {
          selector: "openai:gpt-5",
          access: "policy_only",
          allowed_policies: ["fast"],
        },
      ],
    ).filter((row) => row.selector === "openai:gpt-5")
    expect(reachablePolicies("fast", orphan)).toEqual([])
  })
})

describe("accessImpact and accessUpdate", () => {
  const rows = accessRows("fast", DRAFT, [
    {
      selector: "openai:gpt-5",
      access: "policy_only",
      allowed_policies: ["fast"],
    },
  ])

  it("reports what a save would start refusing and what it would open", () => {
    expect(
      accessImpact(rows, {
        "openai:gpt-5": "direct",
        "openai:gpt-5-nano": "policy_only",
      }),
    ).toEqual({
      granting: [],
      restricting: ["openai:gpt-5-nano"],
      releasing: ["openai:gpt-5"],
    })
  })

  it("reports nothing for a choice equal to what is stored", () => {
    expect(accessImpact(rows, { "openai:gpt-5": "policy_only" })).toEqual({
      granting: [],
      restricting: [],
      releasing: [],
    })
  })

  it("writes only the changed rule", () => {
    expect(accessUpdate(rows, { "openai:gpt-5-nano": "policy_only" })).toEqual({
      models: [{ selector: "openai:gpt-5-nano", access: "policy_only" }],
    })
  })
})
