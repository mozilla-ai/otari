import { describe, expect, it } from "vitest"

import { traceDetail, traceSpan } from "@/tests/traceFixtures"

import { gateVerdict, gatewayEvents, guardrailVerdict } from "./gateway"

const at = (seconds: number) =>
  new Date(Date.parse("2026-10-07T12:00:00Z") + seconds * 1000).toISOString()

function step(id: string, seconds: number, outcome: "ok" | "error" = "ok") {
  return traceSpan({ span_id: id, start_time: at(seconds), outcome })
}

function call(
  id: string,
  request: string,
  seconds: number,
  overrides: Parameters<typeof traceSpan>[0] = {},
) {
  return traceSpan({
    span_id: id,
    parent_span_id: request,
    request_id: request,
    kind: "llm",
    model: "gpt-5",
    provider: "openai",
    start_time: at(seconds),
    ...overrides,
  })
}

function guardrail(
  id: string,
  request: string,
  seconds: number,
  overrides: Parameters<typeof traceSpan>[0] = {},
) {
  return traceSpan({
    span_id: id,
    parent_span_id: request,
    request_id: request,
    kind: "guardrail",
    start_time: at(seconds),
    outcome: "error",
    error_class: "guardrail_flagged",
    attributes: {
      "otari.guardrail.profile": "pii",
      "otari.guardrail.mode": "block",
    },
    ...overrides,
  })
}

describe("guardrailVerdict", () => {
  it("reads a flag by its mode, and by the request when the mode is missing", () => {
    const monitor = guardrail("g", "r", 0, {
      attributes: { "otari.guardrail.mode": "monitor" },
    })
    const unnamed = guardrail("g", "r", 0, { attributes: {} })

    expect(guardrailVerdict(guardrail("g", "r", 0), step("r", 0))).toBe(
      "blocked",
    )
    expect(guardrailVerdict(monitor, step("r", 0))).toBe("flagged")
    expect(guardrailVerdict(unnamed, step("r", 0))).toBe("flagged")
    expect(guardrailVerdict(unnamed, step("r", 0, "error"))).toBe("blocked")
    expect(
      guardrailVerdict(
        guardrail("g", "r", 0, { outcome: "ok", error_class: null }),
        step("r", 0),
      ),
    ).toBe("passed")
  })

  it("says whether a guardrail that could not run stopped the request", () => {
    const unavailable = guardrail("g", "r", 0, {
      error_class: "guardrail_unavailable",
    })

    expect(guardrailVerdict(unavailable, step("r", 0, "error"))).toBe("refused")
    expect(guardrailVerdict(unavailable, step("r", 0))).toBe("unchecked")
  })
})

describe("gatewayEvents", () => {
  it("lists every place the gateway stepped in, in the order it happened", () => {
    const events = gatewayEvents(
      traceDetail({
        spans: [
          step("req-1", 0),
          guardrail("g-1", "req-1", 0, {
            attributes: {
              "otari.guardrail.profile": "pii",
              "otari.guardrail.mode": "monitor",
            },
          }),
          call("llm-1", "req-1", 1),
          step("req-2", 10),
          call("llm-2a", "req-2", 10, {
            outcome: "error",
            recovered: true,
            error_class: "status_429",
          }),
          call("llm-2b", "req-2", 11, {
            model: "claude-sonnet-4-5",
            provider: "anthropic",
          }),
          step("req-3", 20, "error"),
          guardrail("g-3", "req-3", 20),
          traceSpan({
            span_id: "mcp-3",
            parent_span_id: "req-3",
            kind: "mcp_connect",
            start_time: at(21),
            outcome: "error",
            error_class: "mcp_unreachable",
            attributes: { "otari.mcp.server": "github" },
          }),
          step("req-4", 30),
          call("llm-4", "req-4", 30, {
            attributes: {
              "otari.routing.policy": "cheapest",
              "otari.routing.selection_reason": "lowest_cost",
            },
          }),
        ],
      }),
    )

    expect(events.map((e) => [e.spanId, e.word])).toEqual([
      ["g-1", "Flagged"],
      ["llm-2b", "Fallback"],
      ["g-3", "Blocked"],
      ["mcp-3", "Unreachable"],
    ])
    const [flagged, fallback, blocked, mcp] = events
    expect(flagged.title).toBe("Flagged by the pii guardrail")
    expect(fallback.title).toBe(
      "gpt-5 rate-limited, claude-sonnet-4-5 answered",
    )
    // The session going back to its first model is told on the fallback, not as a switch of its own.
    expect(fallback.detail).toBe(
      "OpenAI returned HTTP 429, so routing tried its next model. The next request went back to gpt-5.",
    )
    expect(fallback.requests).toBe("request 2")
    expect(fallback.failureSpanId).toBe("llm-2a")
    expect(blocked).toMatchObject({
      tone: "danger",
      title: "Blocked by the pii guardrail",
    })
    expect(mcp.title).toBe("Could not reach the github MCP server")
  })

  it("reports nothing for a session the gateway only passed through", () => {
    expect(
      gatewayEvents(
        traceDetail({
          spans: [
            step("req-1", 0),
            guardrail("g-1", "req-1", 0, { outcome: "ok", error_class: null }),
            call("llm-1", "req-1", 1),
            call("llm-2", "req-1", 2),
          ],
        }),
      ),
    ).toEqual([])
  })

  it("ignores the model an instrumented agent reports for itself", () => {
    const events = gatewayEvents(
      traceDetail({
        spans: [
          call("llm-1", "req-1", 0),
          call("otlp-1", "req-1", 1, { origin: "otlp", model: "gpt-5-mini" }),
          call("llm-2", "req-2", 2),
        ],
      }),
    )

    expect(events).toEqual([])
  })
})

describe("gateVerdict", () => {
  const gate = (outcome: string, blocked: boolean) =>
    traceSpan({
      kind: "guardrail",
      origin: "otlp",
      attributes: {
        "otari.gate.outcome": outcome,
        "otari.gate.blocked": blocked,
      },
    })

  it("reads a reported gate's own verdict", () => {
    expect(gateVerdict(gate("pass", false))).toBe("passed")
    expect(gateVerdict(gate("fail", true))).toBe("blocked")
    expect(gateVerdict(gate("fail", false))).toBe("flagged")
    expect(gateVerdict(gate("unknown", true))).toBe("refused")
    expect(gateVerdict(gate("error", false))).toBe("unchecked")
  })

  it("is null for the gateway's own guardrails", () => {
    expect(gateVerdict(traceSpan({ kind: "guardrail" }))).toBeNull()
  })
})

describe("gatewayEvents, a fallback read from what followed it", () => {
  const failed = (
    id: string,
    seconds: number,
    errorClass: string,
    model: string,
    recovered = true,
  ) =>
    call(id, "req-1", seconds, {
      model,
      outcome: "error",
      recovered,
      error_class: errorClass,
    })
  const fallbacks = (spans: ReturnType<typeof call>[]) =>
    gatewayEvents(traceDetail({ spans: [step("req-1", 0), ...spans] })).filter(
      (e) => e.word === "Fallback",
    )

  it("keeps a disconnect after an unsuccessful attempt", () => {
    const events = gatewayEvents(
      traceDetail({
        spans: [
          step("req-1", 0),
          failed("a", 1, "status_503", "gpt-5"),
          call("b", "req-1", 2, {
            outcome: "cancelled",
            error_class: "client_disconnected",
          }),
        ],
      }),
    )
    expect(events.map((e) => e.word)).toContain("Disconnected")
  })
  it("distinguishes a new destination from a return", () => {
    const events = gatewayEvents(
      traceDetail({
        spans: [
          step("req-1", 0),
          failed("a", 1, "status_503", "gpt-5"),
          call("b", "req-1", 2, { provider: "fireworks" }),
          step("req-2", 3),
          call("c", "req-2", 4, { provider: "deepseek" }),
        ],
      }),
    )
    expect(events.map((e) => e.word)).toContain("Switched")
    expect(events[0].detail).not.toContain("went back")
  })
  it("says the next candidate answered when one did", () => {
    const [event] = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      call("b", "req-1", 2, { model: "gpt-oss-120b" }),
    ])

    expect(event).toMatchObject({
      tone: "warning",
      title: "gpt-5 rejected the request, gpt-oss-120b answered",
      detail: "OpenAI returned HTTP 400, so routing tried its next model.",
    })
  })

  it("keeps the final classified failure after a retry", () => {
    const events = gatewayEvents(
      traceDetail({
        spans: [
          step("req-1", 0),
          failed("a", 1, "status_503", "gpt-5"),
          failed("b", 2, "status_401", "m", false),
        ],
      }),
    )
    expect(
      events.filter(
        (event) => event.spanId === "b" && event.word === "Key rejected",
      ),
    ).toHaveLength(1)
  })

  it("says the fallback failed too when two candidates all failed", () => {
    const events = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      failed("b", 2, "status_504", "gpt-oss-120b", false),
    ])

    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      tone: "danger",
      title: "gpt-5 failed, gpt-oss-120b failed too",
      detail:
        "Failed with HTTP 400. Routing tried gpt-oss-120b, which failed with HTTP 504. No candidate answered, so the request failed.",
    })
  })

  it("keeps each row true when three candidates all failed", () => {
    const events = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      failed("b", 2, "status_429", "gpt-oss-120b"),
      failed("c", 3, "status_504", "claude-haiku", false),
    ])

    expect(events.map((e) => [e.tone, e.title, e.detail])).toEqual([
      [
        "danger",
        "gpt-5 failed, gpt-oss-120b failed too",
        "Failed with HTTP 400. Routing tried gpt-oss-120b, which failed with HTTP 429.",
      ],
      [
        "danger",
        "gpt-oss-120b failed, claude-haiku failed too",
        "Failed with HTTP 429. Routing tried claude-haiku, which failed with HTTP 504. No candidate answered, so the request failed.",
      ],
    ])
  })

  it("claims neither an answer nor a failure when no later call is visible", () => {
    const [event] = fallbacks([failed("a", 1, "status_400", "gpt-5")])

    expect(event).toMatchObject({
      tone: "warning",
      title: "gpt-5 failed",
      detail: "Failed with HTTP 400. Routing tried the next candidate.",
    })
  })

  it("makes no claim about a next call that was blocked, not failed", () => {
    const [event] = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      call("b", "req-1", 2, {
        model: "gpt-oss-120b",
        outcome: "blocked",
        recovered: false,
      }),
    ])

    expect(event).toMatchObject({
      tone: "warning",
      title: "gpt-5 failed",
      detail: "Failed with HTTP 400. Routing tried the next candidate.",
    })
  })

  it("says no candidate answered only when every later call failed", () => {
    const events = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      failed("b", 2, "status_429", "gpt-oss-120b"),
      call("c", "req-1", 3, { model: "claude-haiku", outcome: "blocked" }),
    ])

    expect(events[0].detail).toBe(
      "Failed with HTTP 400. Routing tried gpt-oss-120b, which failed with HTTP 429.",
    )
  })

  it("says no candidate answered only when the next call ended the request", () => {
    const [first] = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      failed("b", 2, "status_429", "gpt-oss-120b"),
    ])

    expect(first.detail).toBe(
      "Failed with HTTP 400. Routing tried gpt-oss-120b, which failed with HTTP 429.",
    )
  })

  it("does not join calls that carry no request id", () => {
    const spans = [
      failed("a", 1, "status_400", "gpt-5"),
      call("b", "req-2", 2, { model: "gpt-oss-120b" }),
    ].map((span) => ({ ...span, request_id: null }))
    const [event] = fallbacks(spans)

    expect(event.title).toBe("gpt-5 failed")
  })

  it("reads a fallback that starts at the same instant as later", () => {
    const [event] = fallbacks([
      { ...failed("a", 1, "status_400", "gpt-5"), end_time: at(2) },
      call("b", "req-1", 1, {
        model: "gpt-oss-120b",
        end_time: at(3),
      }),
    ])

    expect(event.title).toBe(
      "gpt-5 rejected the request, gpt-oss-120b answered",
    )
  })

  it("orders same-instant calls by their end, then by their position", () => {
    const events = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      failed("b", 1, "status_429", "gpt-oss-120b"),
    ])

    expect(events.map((e) => e.title)).toEqual([
      "gpt-5 failed, gpt-oss-120b failed too",
      "gpt-oss-120b failed",
    ])
  })

  it("ignores later calls of another request", () => {
    const [event] = fallbacks([
      failed("a", 1, "status_400", "gpt-5"),
      call("b", "req-2", 2, { model: "gpt-oss-120b" }),
    ])

    expect(event.title).toBe("gpt-5 failed")
  })
})

describe("gatewayEvents, failures read from what Otari recorded", () => {
  const refused = (id: string, start: number) =>
    call(id, `req-${id}`, start, {
      request_id: `req-${id}`,
      outcome: "error",
      error_class: "status_402",
      error_code: "insufficient_funds",
      error_reason: "wallet_empty",
    })

  it("says once how many requests were refused for want of funds", () => {
    const events = gatewayEvents(
      traceDetail({ spans: [refused("a", 1), refused("b", 2)] }),
    )
    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      word: "Out of funds",
      tone: "danger",
      title: "Out of funds, 2 requests refused",
      action: { label: "Add funds", to: "billing" },
    })
  })

  it("says one request, not one requests", () => {
    const [event] = gatewayEvents(traceDetail({ spans: [refused("a", 1)] }))
    expect(event.title).toBe("Out of funds, 1 request refused")
  })

  it.each([
    [0.0004, 0.0004, "$0.00040 each, $0.00080 total"],
    [0.0004, 0.0006, "$0.0010 total"],
    [0.0004, null, "$0.00040 for 1 priced, 1 unpriced"],
    [null, null, "no price on file"],
  ] as const)("groups fallback costs %s and %s", (a, b, price) => {
    const limited = (id: string, start: number) => [
      step(`req-${id}`, start),
      call(`${id}-1`, `req-${id}`, start, {
        request_id: `req-${id}`,
        provider: "verda",
        outcome: "error",
        recovered: true,
        error_class: "status_429",
      }),
      call(`${id}-2`, `req-${id}`, start + 1, {
        request_id: `req-${id}`,
        provider: "fireworks",
        cost: id === "a" ? a : b,
      }),
    ]
    const events = gatewayEvents(
      traceDetail({ spans: [...limited("a", 1), ...limited("b", 5)] }),
    ).filter((e) => e.word === "Fallback")
    expect(events).toHaveLength(1)
    expect(events[0].title).toBe(
      "Verda rate-limited 2 times, Fireworks AI answered each time",
    )
    expect(events[0].detail).toBe(
      `Fireworks AI answered 2 requests (${price}).`,
    )
  })

  it("names every attempt that failed before one answered", () => {
    const spans = [
      step("req-1", 0),
      call("a", "req-1", 1, {
        request_id: "req-1",
        provider: "verda",
        outcome: "error",
        recovered: true,
        error_class: "status_429",
      }),
      call("b", "req-1", 2, {
        request_id: "req-1",
        provider: "bedrock",
        outcome: "error",
        recovered: true,
        error_class: "status_400",
      }),
      call("c", "req-1", 3, { request_id: "req-1", provider: "fireworks" }),
    ]
    const [event] = gatewayEvents(traceDetail({ spans })).filter(
      (e) => e.word === "Fallback",
    )
    expect(event.title).toBe("2 attempts failed before Fireworks AI answered")
    expect(event.detail).toMatch(
      /^Verda rate-limited, Amazon Bedrock rejected the request\. Fireworks AI answered/,
    )
  })

  it("does not count a disconnect as a failure", () => {
    const [event] = gatewayEvents(
      traceDetail({
        spans: [
          call("a", "req-a", 1, {
            request_id: "req-a",
            outcome: "cancelled",
            error_class: "client_disconnected",
          }),
        ],
      }),
    )
    expect(event).toMatchObject({
      word: "Disconnected",
      tone: "neutral",
      title: "Disconnected, 1 request cut short",
    })
  })
})
