import { describe, expect, it } from "vitest"

import {
  adviceFor,
  classifyFailure,
  type FailureFacts,
  htmlPageTitle,
  plural,
} from "./failure"

const facts = (overrides: Partial<FailureFacts> = {}): FailureFacts => ({
  statusCode: null,
  errorCode: null,
  errorReason: null,
  provider: "bedrock",
  isCancelled: false,
  ...overrides,
})

describe("classifyFailure", () => {
  it("says an empty balance was Otari's refusal, in Astra's words", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 402,
        errorCode: "insufficient_funds",
        errorReason: "wallet_empty",
      }),
      true,
    )
    expect(failure).toMatchObject({
      title: "Out of funds",
      origin: "Refused by Otari, not the provider",
      code: "402 · insufficient_funds · wallet_empty",
      copy: "Your organization had insufficient funds for this request. Add funds in Billing, then try again.",
      action: { label: "Add funds", to: "billing" },
      isCatalogued: false,
      isOtariRefusal: true,
    })
  })

  it("tells a stopped plan from an empty balance", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 402,
        errorCode: "insufficient_funds",
        errorReason: "plan_stopped",
      }),
      true,
    )
    expect(failure.title).toBe("Plan used up")
    expect(failure.action?.label).toBe("Open Billing")
  })

  it("sends an unpaid renewal to the card, not to waiting for the plan to renew", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 402,
        errorCode: "insufficient_funds",
        errorReason: "plan_unpaid",
      }),
      true,
    )
    expect(failure).toMatchObject({
      title: "Plan unpaid",
      copy: "Your plan's renewal is unpaid, and pay as you go is off. Update your card or turn on pay as you go in Billing.",
      action: { label: "Open Billing", to: "billing" },
      isOtariRefusal: true,
    })
  })

  it("says a spend limit refused a 403, not that access was denied", () => {
    expect(
      classifyFailure(
        facts({ statusCode: 403, errorCode: "budget_exceeded" }),
        true,
      ),
    ).toMatchObject({
      kind: "budget",
      title: "Spend limit reached",
      isOtariRefusal: true,
    })
  })

  it("says a missing key scope was refused by Otari and what to do", () => {
    expect(
      classifyFailure(
        facts({ statusCode: 403, errorCode: "key_scope_missing" }),
        true,
      ),
    ).toMatchObject({
      kind: "forbidden",
      title: "Missing key scope",
      origin: "Refused by Otari, not the provider",
      copy: "This API key isn't allowed to do something this request asks for. Edit the key in API keys and turn on the scope named below, or send the request without that tool.",
      isOtariRefusal: true,
      isMessageOpen: true,
    })
  })

  it("reads a 402 with no code as payment required", () => {
    const failure = classifyFailure(facts({ statusCode: 402 }), true)
    expect(failure).toMatchObject({
      kind: "payment_required",
      title: "Payment required",
      code: "402 · no code recorded",
      action: null,
      isMessageOpen: true,
    })
  })

  it("says who answered a rate-limited attempt and what it cost", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 429,
        provider: "verda",
        answer: { provider: "fireworks", cost: 0.011 },
        cost: 0,
      }),
      true,
    )
    expect(failure.origin).toBe("Fireworks AI answered the request")
    expect(failure.copy).toBe(
      "Verda rate-limited this attempt. Fireworks AI answered instead for $0.011.",
    )
    expect(failure.charge).toBe(
      "Already recovered, no retry needed. This attempt was not charged.",
    )
    expect(adviceFor(failure, facts({ statusCode: 429 }), "").next).toBe(
      "Move Verda down the provider order in Routing if it keeps happening.",
    )
  })

  it("marks a rejection another provider recovered as a warning", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 400,
        provider: "bedrock",
        answer: { provider: "fireworks", cost: 0.009 },
      }),
      true,
    )
    expect(failure).toMatchObject({ kind: "rejected", tone: "warning" })
    expect(classifyFailure(facts({ statusCode: 400 }), true).tone).toBe(
      "danger",
    )
  })

  it("keeps a sub-cent charge from reading as nothing", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 429,
        answer: { provider: "fireworks", cost: 0.0004 },
        cost: 0.0004,
      }),
      true,
    )
    expect(failure.copy).toContain("for $0.00040.")
    expect(failure.charge).toMatch(/This attempt cost \$0\.00040\.$/)
  })

  it("uses the shared display floor for a tiny recovered charge", () => {
    const failure = classifyFailure(
      facts({
        statusCode: 429,
        answer: { provider: "fireworks", cost: 0.00001 },
        cost: 0.00002,
      }),
      true,
    )
    expect(failure.copy).toContain("for under $0.0001.")
    expect(failure.charge).toContain("This attempt cost under $0.0001.")
  })

  it("looks up only what came from the provider in the error catalog", () => {
    expect(classifyFailure(facts({ statusCode: 400 }), true).isCatalogued).toBe(
      true,
    )
    expect(classifyFailure(facts({ statusCode: 503 }), true).isCatalogued).toBe(
      true,
    )
    expect(classifyFailure(facts({ statusCode: 401 }), true).isCatalogued).toBe(
      false,
    )
    expect(
      classifyFailure(
        facts({
          statusCode: 402,
          errorCode: "insufficient_funds",
          errorReason: "wallet_empty",
        }),
        true,
      ).isCatalogued,
    ).toBe(false)
  })

  it("gives a recovered rejection one next step from the catalog, never 'nothing to do'", () => {
    const rejected = facts({
      statusCode: 400,
      model: "claude-sonnet-5-5",
      answer: { provider: "fireworks", cost: 0.009 },
      cost: 0,
    })
    const failure = classifyFailure(rejected, true)
    const advice = adviceFor(
      failure,
      rejected,
      "ValidationException: 'reasoning_effort' is not supported for this model.",
    )
    expect(failure.charge).toMatch(/^Already recovered, no retry needed\./)
    expect(`${failure.copy} ${failure.charge}`).not.toMatch(/nothing to do/i)
    expect(advice).toEqual({
      explanation:
        "Amazon Bedrock doesn't accept the reasoning_effort parameter for claude-sonnet-5-5.",
      next: "Remove reasoning_effort from your agent's request.",
      entryId: "parameter-unsupported-quoted",
    })
    expect(failure.isMessageOpen).toBe(true)
  })

  it("falls back to one generic next step when no catalog entry matches", () => {
    const rejected = facts({ statusCode: 400 })
    const advice = adviceFor(
      classifyFailure(rejected, true),
      rejected,
      "ValidationException: The request could not be validated.",
    )
    expect(advice).toEqual({
      explanation: null,
      next: "Fix what Amazon Bedrock's message names in your agent's request.",
      entryId: null,
    })
  })

  it("treats a 402 with no code as payment required", () => {
    const failure = classifyFailure(
      facts({ statusCode: 402, provider: "openrouter" }),
      true,
    )
    expect(failure).toMatchObject({
      kind: "payment_required",
      title: "Payment required",
      action: null,
    })
    expect(failure.copy).not.toMatch(/Add funds in Billing/)
  })

  it("says a call with no provider and no status never reached one", () => {
    const failure = classifyFailure(
      facts({ provider: null, model: "unknown-model" }),
      false,
    )
    expect(failure).toMatchObject({
      kind: "not_sent",
      short: "Not sent",
      next: "Check that unknown-model is listed in Models for this workspace, then send the request again.",
    })
  })

  it("names no provider it was not given", () => {
    const failure = classifyFailure(
      facts({ statusCode: 400, provider: null }),
      true,
    )
    expect(failure.title).toBe("Rejected by the provider")
    expect(failure.copy).toBe(
      "The provider rejected this request with HTTP 400.",
    )
  })

  it("calls a client disconnect neutral, not a failure", () => {
    const failure = classifyFailure(facts({ isCancelled: true }), false)
    expect(failure).toMatchObject({ title: "Disconnected", tone: "neutral" })
    expect(failure.copy).toBe(
      "The client disconnected before the response finished.",
    )
  })

  it("says so when nothing about the failure was recorded", () => {
    const failure = classifyFailure(
      facts({ provider: null, statusCode: 302 }),
      false,
    )
    expect(failure.copy).toBe(
      "The request failed, but Otari didn't receive enough information to determine why.",
    )
  })
})

describe("plural", () => {
  it("counts one as one", () => {
    expect(plural(1, "request")).toBe("1 request")
    expect(plural(2, "request")).toBe("2 requests")
  })
})

describe("htmlPageTitle", () => {
  it("reads an HTML error page by its title", () => {
    expect(
      htmlPageTitle(
        "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head></html>",
      ),
    ).toBe("502 Bad Gateway")
    expect(htmlPageTitle("plain text")).toBeNull()
  })
})

it.each([
  [402, "pricing_required", "Model price missing"],
  [403, "user_blocked", "Blocked by policy"],
  [403, null, "Access denied"],
  [403, "provider_credential_rejected", "Key rejected"],
] as const)(
  "uses the recorded cause for HTTP %i with %s",
  (statusCode, errorCode, title) => {
    expect(classifyFailure(facts({ statusCode, errorCode }), true).title).toBe(
      title,
    )
  },
)

it.each([401, 402, 403, 412])(
  "names the answering provider without assuming a free attempt after %i",
  (statusCode) => {
    const failure = classifyFailure(
      facts({
        statusCode,
        cost: null,
        answer: { provider: "fireworks", cost: 0.01 },
      }),
      true,
    )
    expect(failure.copy).toContain("Fireworks AI answered instead")
    expect(failure.charge).toBe("Already recovered, no retry needed.")
  },
)
