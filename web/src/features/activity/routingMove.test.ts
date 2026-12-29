import { describe, expect, it } from "vitest"

import type { UsageEntry } from "@/client"
import { entry } from "@/tests/activity"
import {
  costOverFirstChoice,
  describeMoveBanner,
  describeMoveSentence,
  describePlanReason,
  describeRecoveredSentence,
  findFailedAttempt,
  formatRates,
  splitSelector,
} from "./routingMove"

const deepseekRates = { input_per_million: 0.28, output_per_million: 0.42 }

function served(overrides: Partial<UsageEntry> = {}): UsageEntry {
  return entry({
    id: "b",
    request_group_id: "grp-9",
    policy_name: "deepseek/deepseek-v3.2",
    provider: "fireworks",
    model: "deepseek-v3.2",
    status: "success",
    attempt_position: 2,
    attempt_count: 2,
    cost: 0.0167,
    first_choice_cost: 0.0076,
    routing_move: "fallback",
    routing_plan: {
      first_choice: "deepseek:deepseek-v3.2",
      first_choice_rates: deepseekRates,
      same_model: true,
      pinned: false,
      attempts: [],
    },
    ...overrides,
  })
}

const failed = entry({
  id: "a",
  request_group_id: "grp-9",
  provider: "deepseek",
  model: "deepseek-v3.2",
  status: "absorbed",
  status_code: 503,
  attempt_position: 1,
  latency_ms: 30_000,
  cost: null,
})

const crossModel = served({
  provider: "openai",
  model: "gpt-5.1",
  cost: 0.0243,
  first_choice_cost: null,
  policy_name: "coding-default",
  routing_plan: {
    first_choice: "anthropic:claude-sonnet-4-5",
    same_model: false,
    pinned: false,
  },
})

describe("describeMoveBanner", () => {
  it("names both providers, the failure, and both prices on a same-model fallback", () => {
    expect(describeMoveBanner(served(), failed)).toEqual({
      tone: "warning",
      title: "DeepSeek failed, so Fireworks AI answered",
      body: "DeepSeek returned HTTP 503 after 30.00 s. It cost $0.017, $0.0091 more than at DeepSeek's rates.",
    })
  })

  it("blames the attempt that failed, not the first choice, when they differ", () => {
    const banner = describeMoveBanner(served({ provider: "deepinfra" }), {
      ...failed,
      provider: "fireworks",
    })
    expect(banner?.title).toBe("Fireworks AI failed, so DeepInfra answered")
    expect(banner?.body).toMatch(/^Fireworks AI returned HTTP 503 /)
  })

  it("drops the failure clause when the failed attempt's row is not on hand", () => {
    expect(describeMoveBanner(served(), undefined)?.body).toBe(
      "It cost $0.017, $0.0091 more than at DeepSeek's rates.",
    )
  })

  it("names models, and no counterfactual, when another model answered", () => {
    const anthropic = entry({
      ...failed,
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      status_code: 529,
      latency_ms: null,
    })
    expect(describeMoveBanner(crossModel, anthropic)).toEqual({
      tone: "warning",
      title: "claude-sonnet-4-5 failed, so gpt-5.1 answered",
      body: "claude-sonnet-4-5 returned HTTP 529. It cost $0.024. Models use different numbers of tokens, so Otari can’t compare costs.",
    })
  })

  it("names providers when a policy's targets serve one model", () => {
    const banner = describeMoveBanner(
      served({
        provider: "azureopenai",
        model: "gpt-4o",
        first_choice_cost: null,
        routing_plan: {
          first_choice: "openai:gpt-4o",
          same_model: false,
          pinned: false,
        },
      }),
      undefined,
    )
    expect(banner?.title).toBe("Azure OpenAI answered after routing moved on")
    expect(banner?.body).toBe("It cost $0.017.")
  })

  it("says no price rather than $0.00 when the served offering is unpriced", () => {
    const body = describeMoveBanner(served({ cost: null }), failed)?.body
    expect(body).toContain(
      "Otari has no price on file for Fireworks AI. At DeepSeek's rates it would have cost $0.0076.",
    )
    expect(body).not.toContain("$0.00 ")
  })

  it("omits the would-have-been clause when the first choice has no price", () => {
    expect(
      describeMoveBanner(served({ first_choice_cost: null }), failed)?.body,
    ).toBe("DeepSeek returned HTTP 503 after 30.00 s. It cost $0.017.")
  })

  it("leaves out the duration of an attempt that did not go first", () => {
    expect(
      describeMoveBanner(served(), { ...failed, attempt_position: 2 })?.body,
    ).toMatch(/^DeepSeek returned HTTP 503\. /)
  })

  it("reads a pinned request as information, with the cache reason", () => {
    expect(
      describeMoveBanner(
        served({
          routing_move: "pinned",
          attempt_position: 1,
          cost: 0.0116,
          first_choice_cost: 0.0023,
        }),
        undefined,
      ),
    ).toEqual({
      tone: "info",
      title: "Stayed on Fireworks AI",
      body: "Fireworks AI answered this session's last request, so this one stayed there to reuse its prompt cache instead of going back to DeepSeek. It cost $0.012, $0.0093 more than at DeepSeek's rates. The next request stays there too while Fireworks AI keeps answering.",
    })
  })

  it("reads a routed request as the ranker's choice, with nothing failed", () => {
    expect(
      describeMoveBanner(served({ routing_move: "routed" }), undefined),
    ).toEqual({
      tone: "info",
      title: "Fireworks AI answered instead of DeepSeek",
      body: "Nothing failed: Fireworks AI ranked ahead of DeepSeek. It cost $0.017, $0.0091 more than at DeepSeek's rates.",
    })
  })

  it.each([
    [
      "behind_own_key",
      "attempts",
      /^Your own key for Fireworks AI goes first, so it answered\. /,
    ],
    [
      "region",
      "attempts",
      /^DeepSeek is outside your region, so Fireworks AI answered\. /,
    ],
    ["cooling", "dropped", /^DeepSeek was cooling down after recent failures/],
  ])(
    "explains a first choice that is %s, among the %s",
    (reason, list, body) => {
      const first = { selector: "deepseek:deepseek-v3.2", reason, detail: "" }
      const routed = served({
        routing_move: "routed",
        routing_plan: {
          first_choice: first.selector,
          same_model: true,
          pinned: false,
          attempts: [],
          dropped: [],
          [list]: [first],
        },
      })
      expect(describeMoveBanner(routed, undefined)?.body).toMatch(body)
    },
  )

  it("says why the ranker passed over a first choice that was cooling down", () => {
    const routed = served({
      routing_move: "routed",
      routing_plan: {
        first_choice: "deepseek:deepseek-v3.2",
        same_model: true,
        pinned: false,
        attempts: [{ selector: "deepseek:deepseek-v3.2", reason: "cooling" }],
      },
    })
    expect(describeMoveBanner(routed, undefined)?.body).toMatch(
      /^DeepSeek was cooling down after recent failures, so Fireworks AI answered\. /,
    )
  })

  it("says nothing for a request that stayed on its first choice", () => {
    expect(describeMoveBanner(served({ routing_move: null }), failed)).toBe(
      null,
    )
  })
})

describe("describeMoveSentence", () => {
  it("names the first choice and its status code on a fallback", () => {
    expect(
      describeMoveSentence(served(), {
        servedBy: "fireworks:deepseek-v3.2",
        servedPosition: 2,
        spilledFrom: [],
        failures: [{ selector: "deepseek:deepseek-v3.2", statusCode: 503 }],
      }),
    ).toEqual({
      tone: "warning",
      lead: "Fell back",
      rest: " from DeepSeek (HTTP 503) to Fireworks AI",
    })
  })

  it("leaves the code out when the failed row is not on the page", () => {
    expect(describeMoveSentence(served(), null)?.rest).toBe(
      " from DeepSeek to Fireworks AI",
    )
  })

  it("says the first choice was not tried on a pinned request", () => {
    expect(
      describeMoveSentence(served({ routing_move: "pinned" }), null),
    ).toEqual({
      tone: "info",
      lead: "Stayed",
      rest: " on Fireworks AI for its cache, not DeepSeek",
    })
  })

  it("names the first choice on a routed request", () => {
    expect(
      describeMoveSentence(served({ routing_move: "routed" }), null)?.rest,
    ).toBe(" to Fireworks AI instead of DeepSeek")
  })

  it("is absent on a row with no move", () => {
    expect(describeMoveSentence(served({ routing_move: null }), null)).toBe(
      null,
    )
  })
})

describe("describeRecoveredSentence", () => {
  const outcome = {
    servedBy: "fireworks:deepseek-v3.2",
    servedPosition: 2,
    spilledFrom: [],
    failures: [{ selector: "deepseek:deepseek-v3.2", statusCode: 503 }],
  }

  it("reads a failed attempt another one recovered as a fallback", () => {
    expect(
      describeRecoveredSentence({ ...failed, routing_plan: null }, outcome),
    ).toEqual({
      tone: "warning",
      lead: "Fell back",
      rest: " from DeepSeek (HTTP 503) to Fireworks AI",
    })
  })

  it("is absent until the request is known to have been answered", () => {
    expect(describeRecoveredSentence(failed, null)).toBe(null)
    expect(
      describeRecoveredSentence(failed, { ...outcome, servedBy: null }),
    ).toBe(null)
  })

  it("is absent on a served row and on a skipped attempt", () => {
    expect(describeRecoveredSentence(served(), outcome)).toBe(null)
    expect(
      describeRecoveredSentence(
        { ...failed, error_message: "Skipped: Rate limit 'x' full" },
        outcome,
      ),
    ).toBe(null)
  })
})

describe("costOverFirstChoice", () => {
  it("is the cost over the first choice's rates", () => {
    expect(costOverFirstChoice(served())).toBeCloseTo(0.0091)
  })

  it("is absent when either side has no price", () => {
    expect(costOverFirstChoice(served({ cost: null }))).toBe(null)
    expect(costOverFirstChoice(served({ first_choice_cost: null }))).toBe(null)
  })

  it("is absent when the request paid no more", () => {
    expect(costOverFirstChoice(served({ cost: 0.0076 }))).toBe(null)
  })
})

describe("findFailedAttempt", () => {
  it("prefers the first choice's row over an earlier failure", () => {
    const other = entry({
      ...failed,
      id: "z",
      provider: "novita",
      attempt_position: 0,
    })
    expect(findFailedAttempt(served(), [other, failed, served()])?.id).toBe("a")
  })

  it("ignores rows of another group and skipped attempts", () => {
    expect(
      findFailedAttempt(served(), [
        { ...failed, request_group_id: "grp-other" },
        { ...failed, id: "s", error_message: "Skipped: Rate limit 'x' full" },
      ]),
    ).toBe(undefined)
  })
})

describe("plan vocabulary", () => {
  it("puts every ranked reason in plain words, and passes an unknown one through", () => {
    expect(describePlanReason("behind_pin")).toBe("skipped to keep the cache")
    expect(describePlanReason("own_key")).toBe("your own key goes first")
    expect(describePlanReason("slow_first_token")).toBe("slow first token")
    expect(describePlanReason(null)).toBe(null)
  })

  it("prints rates per million, and no price when none is on file", () => {
    expect(formatRates(deepseekRates)).toBe("$0.28 / $0.42")
    expect(formatRates(null)).toBe("no price")
  })

  it("splits a selector on its first colon only", () => {
    expect(splitSelector("openai:ft:gpt-4o-mini:org:abc")).toEqual({
      instance: "openai",
      model: "ft:gpt-4o-mini:org:abc",
    })
  })
})
