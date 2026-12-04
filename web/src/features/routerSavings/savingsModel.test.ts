import { describe, expect, it } from "vitest"

import {
  basisOf,
  chartPoints,
  coverageLine,
  formatSaved,
  formatSavedRate,
  isKeptModel,
  isLoss,
  pricedCount,
  savedFraction,
  savedPerSubagent,
  shortModel,
  spentOn,
  swapNames,
} from "@/features/routerSavings/savingsModel"
import { savingsAmounts, subagentSavings } from "@/tests/fixtures"

describe("basisOf", () => {
  it("names how a group's money was arrived at", () => {
    expect(basisOf(savingsAmounts({ measured: 2, estimated: 0 }))).toBe(
      "Measured",
    )
    expect(basisOf(savingsAmounts({ measured: 0, estimated: 3 }))).toBe(
      "Estimated",
    )
    expect(basisOf(savingsAmounts({ measured: 1, estimated: 1 }))).toBe("Mixed")
    expect(
      basisOf(savingsAmounts({ with_outcome: 2, measured: 0, estimated: 0 })),
    ).toBe("Not priced")
    // Nothing reported is not a report without a price.
    expect(basisOf(savingsAmounts({ decisions: 2, with_outcome: 0 }))).toBe(
      "Not reported",
    )
  })
})

describe("the money", () => {
  it("counts the recommendations among what was paid", () => {
    const amounts = savingsAmounts({ actual_cost: 2.5, router_cost: 0.1 })
    expect(spentOn(amounts)).toBeCloseTo(2.6)
    expect(pricedCount(savingsAmounts({ measured: 1, estimated: 3 }))).toBe(4)
  })

  it("keeps the sign of a loss", () => {
    expect(formatSaved(5.5)).toBe("$5.50")
    expect(formatSaved(-0.21)).toBe("-$0.21")
    expect(formatSaved(0)).toBe("$0.00")
  })

  it("does not call an amount that prints as zero a loss", () => {
    expect(isLoss(-0.00004)).toBe(false)
    expect(formatSaved(-0.00004)).toBe("$0.00")
    expect(isLoss(-0.0043)).toBe(true)
    expect(formatSaved(-0.0043)).toBe("-$0.0043")
  })
})

describe("coverageLine", () => {
  it("says which decisions the money counts and which it leaves out", () => {
    const { totals } = subagentSavings()
    expect(coverageLine(totals)).toBe(
      "1 measured, 3 estimated, 1 not reported, 1 not priced",
    )
  })

  it("leaves out a kind there is none of", () => {
    const { totals } = subagentSavings({
      totals: { measured: 0, no_outcome: 0, unpriced: 0 },
    })
    expect(coverageLine(totals)).toBe("3 estimated")
  })
})

describe("chartPoints", () => {
  it("stacks the saving on what was paid, and for a loss what was paid over the baseline", () => {
    const points = chartPoints([
      {
        ...savingsAmounts({ actual_cost: 1, router_cost: 0.5, net_saved: 3 }),
        bucket_start: "2026-11-01T00:00:00Z",
      },
      {
        ...savingsAmounts({ actual_cost: 2, router_cost: 0, net_saved: -1 }),
        bucket_start: "2026-11-02T00:00:00Z",
      },
    ])
    expect(points).toEqual([
      { x: "2026-11-01T00:00:00Z", spent: 1.5, saved: 3, over: 0 },
      { x: "2026-11-02T00:00:00Z", spent: 1, saved: 0, over: 1 },
    ])
  })
})

describe("savedFraction", () => {
  it("is zero where the saving prints as zero", () => {
    expect(
      savedFraction(
        savingsAmounts({
          estimated: 1,
          baseline_cost: 0.08,
          net_saved: -0.00004,
        }),
      ),
    ).toBe(0)
  })

  it("is the share of the baseline that was saved", () => {
    expect(
      savedFraction(
        savingsAmounts({ estimated: 2, baseline_cost: 8, net_saved: 2 }),
      ),
    ).toBeCloseTo(0.25)
  })

  it("keeps the sign of a loss", () => {
    expect(
      savedFraction(
        savingsAmounts({ measured: 1, baseline_cost: 4, net_saved: -1 }),
      ),
    ).toBeCloseTo(-0.25)
  })

  it("is null where nothing is priced, or nothing was asked of the baseline", () => {
    expect(savedFraction(savingsAmounts({ net_saved: 1 }))).toBeNull()
    expect(
      savedFraction(
        savingsAmounts({ estimated: 1, baseline_cost: 0, net_saved: 1 }),
      ),
    ).toBeNull()
  })
})

describe("savedPerSubagent", () => {
  it("splits the saving across the priced subagents", () => {
    expect(
      savedPerSubagent(
        savingsAmounts({ measured: 1, estimated: 1, net_saved: 3 }),
      ),
    ).toBeCloseTo(1.5)
  })

  it("is null where nothing is priced", () => {
    expect(savedPerSubagent(savingsAmounts({ net_saved: 3 }))).toBeNull()
  })
})

describe("shortModel", () => {
  it("drops a provider prefix so both sides of a swap read alike", () => {
    expect(shortModel("anthropic:claude-fable-5-2")).toBe("claude-fable-5-2")
    expect(shortModel("claude-fable-5-2")).toBe("claude-fable-5-2")
    // The `:` is a harness's pin, not a provider prefix, when a path precedes it.
    expect(shortModel("otari/alibaba/qwen3.8-flash:low")).toBe(
      "otari/alibaba/qwen3.8-flash:low",
    )
  })
})

describe("isKeptModel", () => {
  it("is true where the subagent ran on the model it started on", () => {
    expect(
      isKeptModel({
        baseline_model: "anthropic:claude-fable-5-2",
        ran_on: "claude-fable-5-2",
      }),
    ).toBe(true)
    expect(
      isKeptModel({ baseline_model: "opus", ran_on: "claude-haiku-5" }),
    ).toBe(false)
  })

  it("is false for two names that only end alike", () => {
    expect(
      isKeptModel({ baseline_model: "opus:low", ran_on: "haiku:low" }),
    ).toBe(false)
    expect(
      isKeptModel({
        baseline_model: "bedrock:claude-opus-5",
        ran_on: "anthropic:claude-opus-5",
      }),
    ).toBe(false)
  })
})

describe("swapNames", () => {
  it("drops the provider prefixes", () => {
    expect(
      swapNames({
        baseline_model: "anthropic:claude-fable-5-2",
        ran_on: "claude-haiku-5-5",
      }),
    ).toEqual({ baseline: "claude-fable-5-2", ranOn: "claude-haiku-5-5" })
  })

  it("keeps them where two models would otherwise read as one", () => {
    expect(
      swapNames({ baseline_model: "opus:low", ran_on: "haiku:low" }),
    ).toEqual({ baseline: "opus:low", ranOn: "haiku:low" })
  })
})

describe("formatSavedRate", () => {
  it("prints a rate, and its sign for a loss", () => {
    expect(formatSavedRate(0.383)).toBe("38.3%")
    expect(formatSavedRate(-0.25)).toBe("-25.0%")
  })

  it("keeps the rate of a loss past the whole baseline", () => {
    expect(formatSavedRate(-2.1)).toBe("-210.0%")
  })

  it("prints a dash where there is no rate", () => {
    expect(formatSavedRate(null)).toBe("—")
  })
})
