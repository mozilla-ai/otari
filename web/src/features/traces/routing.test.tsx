import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { traceDetail, traceSpan } from "@/tests/traceFixtures"

import { gatewayEvents } from "./gateway"
import { servedBy, spanRouting } from "./routing"
import { ServedBy } from "./ServedBy"

const at = (seconds: number) =>
  new Date(Date.parse("2026-12-17T13:43:00Z") + seconds * 1000).toISOString()

const DEEPSEEK = {
  "otari.routing.first_choice": "deepseek:deepseek-v3.2",
  "otari.routing.first_choice.rate.input": 0.28,
  "otari.routing.first_choice.rate.output": 0.42,
  "otari.routing.first_choice.rate.cache_read": 0.028,
}

function served(
  id: string,
  seconds: number,
  provider: string,
  cost: number | null,
  attributes: Record<string, string | number | boolean> = {},
) {
  return traceSpan({
    span_id: id,
    request_id: `req-${id}`,
    parent_span_id: `req-${id}`,
    kind: "llm",
    model: "deepseek-v3.2",
    provider,
    cost,
    start_time: at(seconds),
    attributes,
  })
}

function failed(id: string, request: string, seconds: number) {
  return traceSpan({
    span_id: id,
    request_id: request,
    parent_span_id: request,
    kind: "llm",
    model: "deepseek-v3.2",
    provider: "deepseek",
    outcome: "error",
    recovered: true,
    error_class: "status_503",
    start_time: at(seconds),
  })
}

// Case A as drawn: two requests on DeepSeek, one fallback to Fireworks AI, then
// three requests the session pin kept on Fireworks AI.
function caseA() {
  const fireworks = {
    ...DEEPSEEK,
    "otari.routing.rate.input": 0.56,
    "otari.routing.rate.output": 1.68,
    "otari.routing.rate.cache_read": 0.28,
  }
  return traceDetail({
    spans: [
      served("1", 0, "deepseek", 0.0057),
      served("2", 10, "deepseek", 0.002),
      failed("3a", "req-3", 20),
      {
        ...served("3", 50, "fireworks", 0.0167, {
          ...fireworks,
          "otari.routing.move": "fallback",
          "otari.routing.first_choice_cost": 0.0077,
        }),
        request_id: "req-3a",
      },
      served("4", 60, "fireworks", 0.0116, {
        ...fireworks,
        "otari.routing.move": "pinned",
        "otari.routing.first_choice_cost": 0.0023,
      }),
      served("5", 70, "fireworks", 0.0131, {
        ...fireworks,
        "otari.routing.move": "pinned",
        "otari.routing.first_choice_cost": 0.0026,
      }),
      traceSpan({ span_id: "req-3", request_id: "req-3" }),
    ].map((span) =>
      span.span_id === "3" ? { ...span, request_id: "req-3" } : span,
    ),
  })
}

describe("spanRouting", () => {
  it("reads the move and what it cost over the first choice", () => {
    const routing = spanRouting(caseA().spans[3])
    expect(routing?.move).toBe("fallback")
    expect(routing?.extra).toBeCloseTo(0.009)
  })

  it("reads nothing off a request its first choice served", () => {
    expect(spanRouting(caseA().spans[0])).toBeNull()
  })

  it("has no difference where the served request has no price", () => {
    const span = served("x", 0, "fireworks", null, {
      ...DEEPSEEK,
      "otari.routing.move": "fallback",
      "otari.routing.first_choice_cost": 0.0076,
    })
    expect(spanRouting(span)?.extra).toBeNull()
  })

  it("ignores a move it does not know", () => {
    const span = served("x", 0, "fireworks", 0.01, {
      "otari.routing.move": "teleported",
    })
    expect(spanRouting(span)).toBeNull()
  })
})

describe("servedBy", () => {
  it("splits the session by provider, first choice first", () => {
    const summary = servedBy(caseA())
    expect(summary?.firstChoice).toBe("DeepSeek")
    expect(
      summary?.rows.map((row) => [
        row.provider,
        row.requests,
        row.isFirstChoice,
      ]),
    ).toEqual([
      ["DeepSeek", 2, true],
      ["Fireworks AI", 3, false],
    ])
    expect(summary?.rows[1].atFirstChoice).toBeCloseTo(0.0126)
    expect(summary?.counts).toEqual({ fallback: 1, pinned: 2, routed: 0 })
    expect(summary?.extra).toBeCloseTo(0.009 + 0.0093 + 0.0105)
  })

  it("leaves a truncated retry without a terminal result unclassified", () => {
    const tally = servedBy(
      traceDetail({ spans: [failed("a", "req-1", 0)] }),
    )?.tally
    expect(tally).toMatchObject({
      requests: 1,
      attempts: 1,
      served: 0,
      failed: 0,
      answeredBy: [],
    })
  })

  it.each(["error", "cancelled", "unknown"] as const)(
    "does not count a provider answer as recovery for a %s gateway result",
    (outcome) => {
      const detail = traceDetail({
        spans: [
          ...(outcome === "unknown"
            ? []
            : [traceSpan({ span_id: "req-1", request_id: "req-1", outcome })]),
          failed("a", "req-1", 0),
          served("1", 1, "fireworks", 0.009),
        ],
      })
      expect(servedBy(detail)?.tally).toMatchObject({
        recovered: 0,
        served: 0,
        failed: outcome === "error" ? 1 : 0,
        cancelled: outcome === "cancelled" ? 1 : 0,
        unservedCharged: true,
      })
      expect(
        gatewayEvents(detail).find((event) => event.word === "Fallback")?.title,
      ).toContain(
        outcome === "error"
          ? "Gateway request failed"
          : outcome === "cancelled"
            ? "Client disconnected"
            : "Gateway completion unknown",
      )
    },
  )

  it("counts requests by id and the attempts each took", () => {
    expect(servedBy(caseA())?.tally).toEqual({
      requests: 5,
      attempts: 6,
      served: 5,
      refused: 0,
      failed: 0,
      cancelled: 0,
      unservedCharged: false,
      recovered: 1,
      answeredBy: [
        { provider: "Fireworks AI", requests: 3 },
        { provider: "DeepSeek", requests: 2 },
      ],
    })
  })

  it("is null when the trace holds no gateway request", () => {
    expect(servedBy(traceDetail({ spans: [] }))).toBeNull()
  })
})

describe("gatewayEvents for routing", () => {
  it("prices a same-model fallback at both offerings and folds the pinned run into one row", () => {
    const events = gatewayEvents(caseA())
    expect(events.map((event) => [event.word, event.requests])).toEqual([
      ["Fallback", "request 3"],
      ["Pinned", "requests 4 to 5"],
    ])
    const [fallback, pinned] = events
    expect(fallback.title).toBe(
      "DeepSeek failed, Fireworks AI answered deepseek-v3.2",
    )
    expect(fallback.detail).toBe(
      "DeepSeek returned HTTP 503. Fireworks AI was next in the plan.",
    )
    expect(
      fallback.rates?.map((row) => [row.provider, row.thisRequest]),
    ).toEqual([
      ["DeepSeek", 0.0077],
      ["Fireworks AI", 0.0167],
    ])
    expect(pinned.title).toBe("Stayed on Fireworks AI for 2 requests")
    expect(pinned.extra).toBeCloseTo(0.0198)
  })
})

describe("ServedBy", () => {
  it("says every request stayed on its first choice when none left it", () => {
    const detail = traceDetail({
      spans: [
        served("1", 0, "deepseek", 0.0057),
        served("2", 5, "deepseek", 0.002),
      ],
    })
    const summary = servedBy(detail)
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText("2 requests. DeepSeek answered both. No fallbacks."),
    ).toBeInTheDocument()
    expect(screen.queryByRole("table")).not.toBeInTheDocument()
  })

  it("says every request was recovered when each one's first attempt failed", () => {
    const spans = [0, 1, 2].flatMap((n) => [
      traceSpan({ span_id: `req-${n}`, request_id: `req-${n}` }),
      failed(`${n}a`, `req-${n}`, n * 10),
      {
        ...served(`${n}`, n * 10 + 1, "fireworks", 0.0004),
        request_id: `req-${n}`,
      },
    ])
    const summary = servedBy(traceDetail({ spans }))
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText(
        "3 requests, 6 attempts. Fireworks AI answered all 3. Each fallback cost $0.00040, $0.0012 total.",
      ),
    ).toBeInTheDocument()
  })

  it("does not apply the first price to every recovered request", () => {
    const spans = [0.0004, 0.0006].flatMap((cost, n) => [
      traceSpan({ span_id: `req-${n}`, request_id: `req-${n}` }),
      failed(`${n}a`, `req-${n}`, n * 10),
      served(String(n), n * 10 + 1, "fireworks", cost),
    ])
    expect(servedBy(traceDetail({ spans }))?.recoveredUnitCost).toBeNull()
  })

  it("explains why a model switch has no comparable price", () => {
    const summary = servedBy(
      traceDetail({
        spans: [
          {
            ...served("1", 1, "openai", 0.0243, {
              "otari.routing.move": "fallback",
              "otari.routing.first_choice": "anthropic:claude-sonnet-4-5",
            }),
            model: "gpt-5.1",
          },
        ],
      }),
    )
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText(/Models use different numbers of tokens/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/has no price on file/)).not.toBeInTheDocument()
  })

  it("distinguishes upstream failures from refusals", () => {
    const summary = servedBy(
      traceDetail({
        spans: [
          failed("a", "req-1", 0),
          { ...failed("b", "req-1", 2), recovered: false },
        ],
      }),
    )
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText("1 request, 2 attempts, failed at no charge."),
    ).toBeInTheDocument()
  })

  it("says a request turned away for funds was refused, not served", () => {
    const summary = servedBy(
      traceDetail({
        spans: [
          served("1", 0, "deepseek", 0.0001),
          {
            ...failed("2", "req-2", 5),
            recovered: false,
            error_class: "status_402",
          },
          {
            ...failed("3", "req-3", 9),
            recovered: false,
            error_class: "status_402",
          },
        ],
      }),
    )
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText(
        "3 requests: 1 served, 2 refused at no charge. DeepSeek answered the one served. No fallbacks.",
      ),
    ).toBeInTheDocument()
  })

  it("counts failed and refused requests apart", () => {
    const summary = servedBy(
      traceDetail({
        spans: [
          { ...failed("a", "req-1", 0), recovered: false },
          {
            ...failed("b", "req-2", 5),
            recovered: false,
            error_class: "status_402",
          },
        ],
      }),
    )
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(
      screen.getByText("2 requests: 1 failed, 1 refused at no charge."),
    ).toBeInTheDocument()
  })

  it("reads a request with no price as no price, never as free", () => {
    const detail = traceDetail({
      spans: [
        served("1", 0, "deepseek", 0.0077),
        served("2", 5, "fireworks", null, {
          ...DEEPSEEK,
          "otari.routing.move": "fallback",
          "otari.routing.first_choice_cost": 0.0076,
        }),
      ],
    })
    const summary = servedBy(detail)
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(screen.getByText("no price")).toBeInTheDocument()
    expect(screen.queryByText(/\+\$/)).not.toBeInTheDocument()
    expect(
      screen.getByText(/1 request had no price on file/),
    ).toBeInTheDocument()
  })

  it("says how much of the cost is above the first choice's rates, and why", () => {
    const summary = servedBy(caseA())
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(screen.getByText("$0.029")).toHaveClass("text-warning")
    expect(
      screen.getByText(
        /is above DeepSeek's rates for the same tokens: 1 fell back after a failure and 2 stayed where the last answer came from, for its cache\.$/,
      ),
    ).toBeInTheDocument()
  })

  it("agrees the noun with a single routed request", () => {
    const detail = traceDetail({
      spans: [
        served("1", 0, "deepseek", 0.0037),
        served("2", 5, "fireworks", 0.0095, {
          ...DEEPSEEK,
          "otari.routing.move": "routed",
          "otari.routing.first_choice_cost": 0.0043,
        }),
      ],
    })
    const summary = servedBy(detail)
    if (!summary) throw new Error("expected a summary")
    render(<ServedBy served={summary} />)
    expect(screen.getByText(/: 1 was routed elsewhere\.$/)).toBeInTheDocument()
  })
})

it("never labels an interrupted request as failed", () => {
  const interrupted = {
    ...failed("a", "r", 0),
    recovered: false,
    outcome: "cancelled" as const,
  }
  expect(servedBy(traceDetail({ spans: [interrupted] }))?.tally.failed).toBe(0)
})
it("does not compare a full bill against a partial baseline", () => {
  const summary = servedBy(
    traceDetail({
      spans: [
        served("1", 0, "fireworks", 0.02, {
          ...DEEPSEEK,
          "otari.routing.move": "fallback",
          "otari.routing.first_choice_cost": 0.01,
        }),
        served("2", 1, "fireworks", 0.04, {
          "otari.routing.first_choice": "openai:gpt-5",
          "otari.routing.move": "routed",
        }),
      ],
    }),
  )
  expect(summary?.firstChoice).toBeNull()
  expect(summary?.rows[0].atFirstChoice).toBeNull()
})

it("compares the plan's first choice even if the pinned provider failed", () => {
  const detail = caseA()
  const attempt = detail.spans.find((span) => span.span_id === "3a")
  if (!attempt) throw new Error("Missing failed attempt")
  attempt.provider = "openai"
  const [event] = gatewayEvents(detail)
  expect(event.title).toContain("OpenAI failed")
  expect(event.rates?.[0].provider).toBe("DeepSeek")
  expect(event.ratesNote).toContain("DeepSeek")
})

it("never claims a missing price for a policy that does not record an estimate", () => {
  const detail = traceDetail({
    spans: [
      served("1", 1, "fireworks", 0.0243, {
        "otari.routing.move": "routed",
        "otari.routing.first_choice": "deepseek:deepseek-v3.2",
        "otari.routing.first_choice.rate.input": 0.28,
        "otari.routing.first_choice.rate.output": 0.42,
      }),
    ],
  })
  detail.spans[0].model = "deepseek-v3.2"
  const summary = servedBy(detail)
  if (!summary) throw new Error("expected a summary")
  render(<ServedBy served={summary} />)
  expect(
    screen.getByText(
      /1 was routed elsewhere\. Otari has no estimate of what DeepSeek would have cost\./,
    ),
  ).toBeInTheDocument()
  expect(gatewayEvents(detail)[0].detail).not.toContain("higher price")
})
