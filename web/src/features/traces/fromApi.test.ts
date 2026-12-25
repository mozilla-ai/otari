// @vitest-environment jsdom
import { describe, expect, it } from "vitest"

import {
  gateSummary,
  traceDetail,
  traceSpan,
  traceSummary,
} from "@/tests/traceFixtures"

import { PRIVATE_NO_INPUT } from "./explain"
import { toTrace } from "./fromApi"
import { summarizeTrace } from "./types"

describe("toTrace", () => {
  it("draws a session's spans as observations under the steps they belong to", () => {
    const trace = toTrace(traceSummary(), traceDetail())
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    // One turn is not wrapped in a turn of its own.
    expect(trace.observations.some((o) => o.id.startsWith("turn-"))).toBe(false)
    expect(byId.get("req-1")).toMatchObject({
      type: "SPAN",
      name: "Request",
      parentObservationId: null,
      startMs: 0,
      endMs: 10_000,
    })
    expect(byId.get("llm-1")).toMatchObject({
      type: "GENERATION",
      name: "gpt-5",
      parentObservationId: "req-1",
      promptTokens: 10,
      completionTokens: 2,
      cost: 0.01,
      level: "DEFAULT",
    })
    expect(byId.get("call-toolu_1")).toMatchObject({
      type: "TOOL",
      name: "Bash",
      parentObservationId: "req-1",
      startMs: 10_000,
      endMs: 60_000,
    })
    expect(byId.get("call-toolu_1")?.metadata?.Timing).toBe("Approximate")
  })

  it("says a span took what its row says, not a millisecond more", () => {
    // 2.539 ms long, so it states 3 ms; its timestamps are 2 ms apart.
    const detail = traceDetail({
      spans: [
        traceSpan({
          span_id: "call-read",
          kind: "tool",
          tool_name: "Read",
          start_time: "2026-10-07T12:00:00.268400Z",
          end_time: "2026-10-07T12:00:00.270939Z",
          duration_ms: 3,
        }),
      ],
    })

    const read = toTrace(traceSummary(), detail).observations.find(
      (o) => o.id === "call-read",
    )

    expect((read?.endMs ?? 0) - (read?.startMs ?? 0)).toBe(2)
    expect(read?.explain?.facts).toContainEqual(["Took", "2 ms"])
  })

  it("draws a request that made one model request and nothing else as that one", () => {
    const detail = traceDetail()
    const spans = [
      ...detail.spans,
      traceSpan({
        span_id: "req-3",
        start_time: "2026-10-07T12:01:10Z",
        end_time: "2026-10-07T12:01:20Z",
      }),
      traceSpan({
        span_id: "llm-3",
        parent_span_id: "req-3",
        kind: "llm",
        model: "gpt-5",
        start_time: "2026-10-07T12:01:10Z",
      }),
      traceSpan({
        span_id: "prompt-1",
        operation: "interaction",
        start_time: "2026-10-07T12:01:20Z",
      }),
      traceSpan({
        span_id: "llm-4",
        parent_span_id: "prompt-1",
        kind: "llm",
        model: "gpt-5",
        start_time: "2026-10-07T12:01:20Z",
      }),
    ]
    const turns = [
      { ...detail.turns[0], step_ids: ["req-1", "req-2", "req-3"] },
      {
        ...detail.turns[0],
        index: 1,
        started_at: "2026-10-07T12:01:20Z",
        step_ids: ["prompt-1"],
      },
    ]
    const trace = toTrace(traceSummary(), { ...detail, spans, turns })
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    // The lone call takes its request's row, under the request's own parent.
    expect(byId.has("req-3")).toBe(false)
    expect(byId.get("llm-3")).toMatchObject({
      type: "GENERATION",
      parentObservationId: "turn-0",
    })
    // A call beside a tool, or one that failed where its request did not,
    // keeps the request it belongs to.
    expect(byId.get("llm-1")?.parentObservationId).toBe("req-1")
    expect(byId.get("llm-2")?.parentObservationId).toBe("req-2")
    // An agent's prompt is not a gateway request, so it keeps its row.
    expect(byId.get("prompt-1")?.name).toBe("Prompt")
    expect(byId.get("llm-4")?.parentObservationId).toBe("prompt-1")
  })

  it("keeps a lone call's request when the request carries content of its own", () => {
    const detail = traceDetail()
    const spans = [
      ...detail.spans,
      traceSpan({
        span_id: "req-3",
        start_time: "2026-10-07T12:01:10Z",
        content: { prompt: "fix the flaky test" },
      }),
      traceSpan({
        span_id: "llm-3",
        parent_span_id: "req-3",
        kind: "llm",
        start_time: "2026-10-07T12:01:10Z",
      }),
    ]
    const turns = [
      { ...detail.turns[0], step_ids: ["req-1", "req-2", "req-3"] },
    ]
    const trace = toTrace(traceSummary(), { ...detail, spans, turns })
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.has("req-3")).toBe(true)
    expect(byId.get("llm-3")?.parentObservationId).toBe("req-3")
  })

  it("carries a model request's context window and the sizes the gateway kept of it", () => {
    const detail = traceDetail()
    const spans = detail.spans.map((span) =>
      span.span_id === "llm-1"
        ? {
            ...span,
            context_window: 200_000,
            attributes: {
              "otari.context.system_chars": 40,
              "otari.context.user_chars": 60,
              "otari.context.message_count": 2,
            },
          }
        : span,
    )
    const trace = toTrace(traceSummary(), { ...detail, spans })
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("llm-1")).toMatchObject({
      contextWindow: 200_000,
      context: { system: 40, user: 60, messageCount: 2, tools: 0 },
    })
    expect(byId.get("llm-2")?.contextWindow).toBeUndefined()
    expect(byId.get("llm-2")?.context).toBeUndefined()
  })

  it("carries a call's cache and reasoning counts, and a turn's cached reads", () => {
    const detail = traceDetail()
    const spans = detail.spans.map((span) =>
      span.span_id === "llm-1"
        ? {
            ...span,
            cache_read_tokens: 6,
            cache_write_tokens: 2,
            reasoning_tokens: 1,
          }
        : span,
    )
    const turns = [
      { ...detail.turns[0], cache_read_tokens: 6 },
      { ...detail.turns[0], index: 1, step_ids: ["req-2"] },
    ]
    const trace = toTrace(traceSummary(), { ...detail, spans, turns })
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("llm-1")).toMatchObject({
      promptTokens: 10,
      cachedTokens: 6,
      cacheWriteTokens: 2,
      reasoningTokens: 1,
    })
    expect(byId.get("turn-0")?.cachedTokens).toBe(6)
  })

  describe("a recovered failure", () => {
    const attempt = (
      id: string,
      seconds: number,
      overrides: Parameters<typeof traceSpan>[0] = {},
    ) =>
      traceSpan({
        span_id: id,
        parent_span_id: "req-1",
        request_id: "req-1",
        kind: "llm",
        model: "gpt-5",
        start_time: new Date(
          Date.parse("2026-10-07T12:00:00Z") + seconds * 1000,
        ).toISOString(),
        ...overrides,
      })
    const failedAttempt = (id: string, seconds: number, recovered: boolean) =>
      attempt(id, seconds, {
        outcome: "error",
        recovered,
        error_class: "status_504",
      })
    const read = (spans: ReturnType<typeof attempt>[], id: string) => {
      const trace = toTrace(
        traceSummary(),
        traceDetail({ spans: [traceSpan({ span_id: "req-1" }), ...spans] }),
      )
      return trace.observations.find((o) => o.id === id)
    }

    it("leaves a missing successor unresolved", () => {
      const row = read([failedAttempt("a", 1, true)], "a")
      expect(row?.chip).toEqual({ label: "Retry", tone: "warning" })
      expect(row?.failure?.retryOutcome).toBe("unknown")
    })

    it("distinguishes a cancelled retry from a missing successor", () => {
      const spans = [
        failedAttempt("a", 1, true),
        failedAttempt("b", 2, true),
        attempt("c", 3, { outcome: "cancelled" }),
      ]
      for (const id of ["a", "b"]) {
        const row = read(spans, id)
        expect(row?.failure).toMatchObject({
          retryOutcome: "cancelled",
          isCancelled: false,
        })
        expect(row?.statusMessage).toContain(
          "client disconnected during the retry",
        )
        expect(row?.chip?.tone).toBe("warning")
      }
      expect(read(spans, "c")?.chip?.label).toBe("Disconnected")
    })

    it("does not hide a failed turn behind an answered fallback", () => {
      const base = traceDetail()
      const trace = toTrace(
        traceSummary(),
        traceDetail({
          turns: [
            { ...base.turns[0], state: "failed", step_ids: ["req-1"] },
            { ...base.turns[0], index: 1, step_ids: ["req-2"] },
          ],
          spans: [
            traceSpan({ span_id: "req-1" }),
            failedAttempt("a", 1, true),
            attempt("b", 2),
            traceSpan({ span_id: "req-2" }),
          ],
        }),
      )
      const turn = trace.observations.find((row) => row.id === "turn-0")
      expect(turn?.level).toBe("ERROR")
      expect(turn?.chip).toBeUndefined()
    })

    it("is a warning, recovered by a fallback, when a later call answered", () => {
      const recovered = read(
        [failedAttempt("a", 1, true), attempt("b", 2)],
        "a",
      )

      expect(recovered?.level).toBe("WARNING")
      expect(recovered?.statusMessage).toBe("HTTP 504, recovered by a fallback")
    })

    it("is an error when the only later call failed too", () => {
      const first = read(
        [failedAttempt("a", 1, true), failedAttempt("b", 2, false)],
        "a",
      )

      expect(first?.level).toBe("ERROR")
      expect(first?.statusMessage).toBe("HTTP 504, the fallback also failed")
    })

    it("is an error at every step of a chain that never answered", () => {
      const spans = [
        failedAttempt("a", 1, true),
        failedAttempt("b", 2, true),
        failedAttempt("c", 3, false),
      ]

      expect(read(spans, "a")?.statusMessage).toBe(
        "HTTP 504, the fallback also failed",
      )
      expect(read(spans, "b")?.level).toBe("ERROR")
    })

    it("claims neither outcome when the next call was blocked", () => {
      const recovered = read(
        [failedAttempt("a", 1, true), attempt("b", 2, { outcome: "blocked" })],
        "a",
      )

      expect(recovered?.level).toBe("WARNING")
      expect(recovered?.statusMessage).toBe(
        "HTTP 504, routing tried the next candidate",
      )
    })

    it("does not join calls that carry no request id", () => {
      const recovered = read(
        [
          { ...failedAttempt("a", 1, true), request_id: null },
          { ...attempt("b", 2), request_id: null },
        ],
        "a",
      )

      expect(recovered?.statusMessage).toBe(
        "HTTP 504, routing tried the next candidate",
      )
    })

    it("reads a fallback that starts at the same instant as later", () => {
      const recovered = read(
        [failedAttempt("a", 1, true), attempt("b", 1)],
        "a",
      )

      expect(recovered?.statusMessage).toBe("HTTP 504, recovered by a fallback")
    })

    it("claims neither outcome when no later call is visible", () => {
      const recovered = read([failedAttempt("a", 1, true)], "a")

      expect(recovered?.level).toBe("WARNING")
      expect(recovered?.statusMessage).toBe(
        "HTTP 504, routing tried the next candidate",
      )
    })

    it("keeps the cost of the shared fixture, whose recovered call has no later one", () => {
      const trace = toTrace(traceSummary(), traceDetail())
      const recovered = trace.observations.find((o) => o.id === "llm-2")

      expect(recovered?.level).toBe("WARNING")
      expect(recovered?.statusMessage).toBe(
        "error, routing tried the next candidate",
      )
      expect(summarizeTrace(trace).totalCost).toBe(0.01)
    })
  })

  it("draws guardrail checks and MCP connections as their own types", () => {
    const trace = toTrace(
      traceSummary({ api_key_id: "key-1" }),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "g-1",
            parent_span_id: "req-1",
            kind: "guardrail",
            outcome: "error",
            error_class: "guardrail_flagged",
            attributes: {
              "otari.guardrail.profile": "pii",
              "otari.guardrail.mode": "monitor",
            },
          }),
          traceSpan({
            span_id: "mcp-1",
            parent_span_id: "req-1",
            kind: "mcp_connect",
            outcome: "error",
            error_class: "mcp_unreachable",
            attributes: { "otari.mcp.server": "github" },
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    // A monitor-mode flag let the request through, so it is not an error.
    expect(byId.get("g-1")).toMatchObject({
      type: "GUARDRAIL",
      name: "pii",
      level: "WARNING",
    })
    expect(byId.get("mcp-1")).toMatchObject({
      type: "MCP",
      name: "github",
      level: "ERROR",
    })
    expect(trace.gateway).toMatchObject({ apiKeyId: "key-1", cost: 0.02 })
    expect(trace.gateway?.events.map((e) => e.word)).toEqual([
      "Flagged",
      "Unreachable",
    ])
  })

  it("draws a tool a hook refused as blocked, with who refused it, not as an error", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1", origin: "otlp" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            origin: "otlp",
            tool_name: "Edit",
            outcome: "blocked",
            attributes: {
              "otari.tool.decision": "reject",
              "otari.tool.decision_source": "hook",
            },
          }),
        ],
      }),
    )

    expect(trace.observations.find((o) => o.id === "tool-1")).toMatchObject({
      level: "WARNING",
      statusMessage: "Blocked by a hook before it ran.",
    })
  })

  it("totals a session's cache tokens and says a cost the agent reported is at API prices", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({
            span_id: "llm-1",
            kind: "llm",
            origin: "otlp",
            input_tokens: 8510,
            output_tokens: 2,
            cache_read_tokens: 8000,
            cache_write_tokens: 500,
            cost: 0.25,
          }),
        ],
      }),
    )

    expect(summarizeTrace(trace)).toMatchObject({
      promptTokens: 8510,
      cachedTokens: 8000,
      cacheWriteTokens: 500,
      totalCost: 0.25,
    })
    expect(trace.gateway?.isAtApiPrices).toBe(true)
  })

  it("gives a turn what everything under it cost, a subagent's requests included", () => {
    const detail = traceDetail()
    const [first] = detail.turns
    const spans = [
      ...detail.spans,
      // A request the tool call's subagent made, which the API's own figure
      // for the turn leaves out.
      traceSpan({
        span_id: "llm-sub",
        parent_span_id: "call-toolu_1",
        kind: "llm",
        model: "gpt-5",
        cost: 0.03,
      }),
    ]
    // Turns are drawn as rows once a session has more than one.
    const trace = toTrace(traceSummary(), {
      ...detail,
      spans,
      turns: [
        { ...first, cost: 0.01 },
        { ...first, index: 1, step_ids: [], cost: 0 },
      ],
    })
    const [turn, empty] = trace.observations.filter((o) => o.isRollup)

    expect(turn.cost).toBeCloseTo(0.04)
    expect(empty.cost).toBeUndefined()
    // Counted once in the session's total, not again on the turn's row.
    expect(summarizeTrace(trace).totalCost).toBeCloseTo(0.04)
  })

  it("does not say a session the gateway served is at API prices", () => {
    const trace = toTrace(traceSummary(), traceDetail())

    expect(trace.gateway?.isAtApiPrices).toBe(false)
  })

  it("marks a tool call that returned an error as a result the agent read, not an error", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1", origin: "otlp" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            origin: "otlp",
            tool_name: "Bash",
            attributes: { "otari.tool.succeeded": false },
          }),
        ],
      }),
    )

    expect(trace.observations.find((o) => o.id === "tool-1")).toMatchObject({
      level: "DEFAULT",
      returnedError: true,
      statusMessage: expect.stringMatching(
        /^Returned an error, which the agent read/,
      ),
    })
  })

  it("draws a gate that blocked a tool call as a warning that explains it, not an error", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        gates: [
          gateSummary({
            gate_id: "no-changelog",
            message: "CHANGELOG.md is generated.",
          }),
        ],
        spans: [
          traceSpan({ span_id: "req-1", origin: "otlp" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            origin: "otlp",
            tool_name: "Edit",
            outcome: "blocked",
            attributes: {
              "otari.tool.decision": "reject",
              "otari.tool.decision_source": "hook",
            },
          }),
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "tool-1",
            kind: "guardrail",
            origin: "otlp",
            outcome: "blocked",
            attributes: {
              "otari.guardrail.profile": "no-changelog",
              "otari.guardrail.mode": "block",
              "otari.gate.id": "no-changelog",
              "otari.gate.outcome": "fail",
              "otari.gate.blocked": true,
            },
          }),
          traceSpan({
            span_id: "gate-2",
            parent_span_id: "req-1",
            kind: "guardrail",
            origin: "otlp",
            attributes: {
              "otari.guardrail.profile": "docs-updated",
              "otari.guardrail.mode": "monitor",
              "otari.gate.id": "docs-updated",
              "otari.gate.outcome": "fail",
              "otari.gate.blocked": false,
            },
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("tool-1")).toMatchObject({
      level: "WARNING",
      statusMessage:
        "Blocked by no-changelog before it ran. CHANGELOG.md is generated.",
    })
    expect(byId.get("tool-1:gates")).toMatchObject({
      name: "Gates · 1 blocked",
      parentObservationId: "tool-1",
      level: "WARNING",
    })
    expect(byId.get("req-1:gates")).toMatchObject({
      name: "Gates · 1 flagged",
    })
    expect(byId.get("gate-1")).toMatchObject({
      name: "no-changelog",
      parentObservationId: "tool-1:gates",
      level: "WARNING",
      statusMessage: "Blocked the agent's action. CHANGELOG.md is generated.",
    })
    expect(byId.get("gate-2")).toMatchObject({
      level: "WARNING",
      statusMessage: "Flagged. The gate is advisory, so the agent went ahead.",
    })
  })

  it("gives a judge gate's check the model its calls ran on, their tokens and their cost", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({
            span_id: "judge",
            kind: "guardrail",
            origin: "otlp",
            model: "claude-haiku-4-5-20251001",
            input_tokens: 6693,
            output_tokens: 111,
            cache_write_tokens: 6684,
            cost: 0.0139,
            attributes: {
              "otari.gate.id": "writing-style",
              "otari.gate.outcome": "pass",
            },
          }),
          traceSpan({
            span_id: "path",
            kind: "guardrail",
            origin: "otlp",
            attributes: {
              "otari.gate.id": "no-changelog",
              "otari.gate.outcome": "pass",
            },
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("judge")?.gate?.judge).toEqual({
      model: "claude-haiku-4-5-20251001",
      inputTokens: 6693,
      outputTokens: 111,
      cacheReadTokens: 0,
      cacheWriteTokens: 6684,
      cost: 0.0139,
    })
    expect(byId.get("path")?.gate?.judge).toBeNull()
  })

  it("shows what a span was about as its input, where content was kept", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1", content: { prompt: "Fix the test" } }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "Bash",
            content: { command: "pytest -x" },
          }),
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "tool-1",
            kind: "guardrail",
            content: { "gate.evidence": "pytest -x", "gate.detail": "ok" },
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("req-1")?.input).toBe("Fix the test")
    expect(byId.get("tool-1")).toMatchObject({
      name: "Bash · pytest -x",
      input: "pytest -x",
    })
    expect(byId.get("gate-1")?.input).toEqual({
      "gate.evidence": "pytest -x",
      "gate.detail": "ok",
    })
    expect(byId.get("req-1")?.noInput).toBeUndefined()
    expect(byId.get("tool-1")?.noInput).toBeUndefined()
  })

  it("says why a span has no input, and links how to keep it where it could be kept", () => {
    const tool = (
      span_id: string,
      tool_name: string,
      origin: "gateway" | "otlp" = "otlp",
    ) =>
      traceSpan({
        span_id,
        parent_span_id: "req-1",
        kind: "tool",
        tool_name,
        origin,
        // Claude Code names its tool spans' operation "tool".
        operation: origin === "otlp" ? "tool" : "execute_tool",
      })
    const base = traceDetail()
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        turns: [{ ...base.turns[0], step_ids: ["prompt-1", "req-1"] }],
        spans: [
          traceSpan({
            span_id: "prompt-1",
            operation: "interaction",
            origin: "otlp",
            opens_turn: true,
          }),
          traceSpan({ span_id: "req-1" }),
          traceSpan({ span_id: "llm-1", parent_span_id: "req-1", kind: "llm" }),
          tool("bash-1", "Bash"),
          tool("read-1", "Read"),
          tool("fetch-1", "WebFetch"),
          // Read off a request the gateway routed, which keeps its arguments.
          tool("routed-1", "Bash", "gateway"),
          // Another exporter's tool, which Otari keeps nothing of.
          traceSpan({
            span_id: "other-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "Bash",
            origin: "otlp",
            operation: "execute_tool",
          }),
          tool("proto-1", "constructor"),
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "bash-1",
            kind: "guardrail",
            origin: "otlp",
            attributes: {
              "otari.gate.id": "no-push",
              "otari.gate.outcome": "pass",
            },
          }),
          traceSpan({
            span_id: "mcp-1",
            parent_span_id: "req-1",
            kind: "mcp_connect",
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))
    const docs =
      "https://github.com/mozilla-ai/otari/blob/main/docs/sessions.md#keep-what-a-session-was-about"

    expect(byId.get("prompt-1")?.explain?.sentence).toBe(
      "A turn the agent took.",
    )
    expect(byId.get("prompt-1")?.noInput).toEqual({
      sentence: "Its prompt is not shown.",
      docsHref: docs,
    })
    expect(byId.get("bash-1")?.noInput).toEqual({
      sentence: "Its command is not shown.",
      docsHref: docs,
    })
    expect(byId.get("read-1")?.noInput).toEqual({
      sentence: "Its file path is not shown.",
      docsHref: docs,
    })
    expect(byId.get("gate-1")?.noInput).toEqual({
      sentence: "What the gate checked is not shown.",
      docsHref: docs,
    })
    expect(byId.get("req-1")?.noInput).toEqual({
      sentence: "A request that continues a turn keeps nothing of its own.",
    })
    expect(byId.get("llm-1")?.noInput).toEqual({
      sentence: "Otari never keeps what a model request sent or got back.",
    })
    expect(byId.get("fetch-1")?.noInput).toEqual({
      sentence: "Otari keeps no content for this tool.",
    })
    expect(byId.get("routed-1")?.noInput).toEqual({
      sentence: "Its arguments are not shown.",
      docsHref: docs,
    })
    expect(byId.get("other-1")?.noInput).toEqual({
      sentence: "Otari keeps no content for this tool.",
    })
    expect(byId.get("proto-1")?.noInput).toEqual({
      sentence: "Otari keeps no content for this tool.",
    })
    expect(byId.get("mcp-1")?.noInput).toEqual({
      sentence: "Otari keeps no content for this kind of span.",
    })
  })

  it("links how to keep a routed request's prompt and its tool calls' arguments", () => {
    const trace = toTrace(traceSummary(), traceDetail())
    const byId = new Map(trace.observations.map((o) => [o.id, o]))
    const docs =
      "https://github.com/mozilla-ai/otari/blob/main/docs/sessions.md#keep-what-a-session-was-about"

    expect(byId.get("req-1")?.noInput).toEqual({
      sentence: "Its prompt is not shown.",
      docsHref: docs,
    })
    expect(byId.get("call-toolu_1")?.noInput).toEqual({
      sentence: "Its arguments are not shown.",
      docsHref: docs,
    })
    expect(byId.get("req-2")?.noInput).toEqual({
      sentence: "A request that continues a turn keeps nothing of its own.",
    })
    expect(byId.get("llm-2")?.noInput).toEqual({
      sentence: "Otari never keeps what a model request sent or got back.",
    })
  })

  it("keeps the prompt hint on a call that took its turn-opening request's row", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1", opens_turn: true }),
          traceSpan({ span_id: "llm-1", parent_span_id: "req-1", kind: "llm" }),
          traceSpan({ span_id: "req-2" }),
          traceSpan({ span_id: "llm-2", parent_span_id: "req-2", kind: "llm" }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.has("req-1")).toBe(false)
    expect(byId.get("llm-1")?.noInput).toEqual({
      sentence: "Its prompt is not shown.",
      docsHref:
        "https://github.com/mozilla-ai/otari/blob/main/docs/sessions.md#keep-what-a-session-was-about",
    })
    expect(byId.has("req-2")).toBe(false)
    expect(byId.get("llm-2")?.noInput).toEqual({
      sentence: "Otari never keeps what a model request sent or got back.",
    })
  })

  it("shows what a tool returned as its output, apart from its input", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "ls",
            content: { "tool.input": '{"p":"."}', "tool.output": "a.txt" },
          }),
        ],
      }),
    )
    const tool = trace.observations.find((o) => o.id === "tool-1")

    expect(tool).toMatchObject({ input: '{"p":"."}', output: "a.txt" })
  })

  it("says a span's content is private where the reader may not open it", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({ span_id: "tool-1", kind: "tool", content_private: true }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    // Said where a span without input says why, not as the agent's input.
    expect(byId.get("tool-1")?.noInput).toBe(PRIVATE_NO_INPUT)
    expect(byId.get("tool-1")?.input).toBeUndefined()
    expect(byId.get("req-1")?.noInput).not.toBe(PRIVATE_NO_INPUT)
    expect(byId.get("req-1")?.input).toBeUndefined()
  })

  it("gives every gate of a check what the check read, sent on one of them", () => {
    const gate = (span_id: string, gateId: string, otel_trace_id: string) =>
      traceSpan({
        span_id,
        parent_span_id: "tool-1",
        kind: "guardrail",
        origin: "otlp",
        otel_trace_id,
        attributes: {
          "otari.gate.id": gateId,
          "otari.gate.outcome": "pass",
          "otari.gate.blocked": false,
        },
      })
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
          }),
          {
            ...gate("gate-1", "no-changelog", "check-a"),
            content: { "gate.evidence": "CHANGELOG.md" },
          },
          gate("gate-2", "no-lockfile", "check-a"),
          gate("gate-3", "no-changelog", "check-b"),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("gate-1")?.gate?.evidence).toBe("CHANGELOG.md")
    expect(byId.get("gate-2")?.gate?.evidence).toBe("CHANGELOG.md")
    expect(byId.get("gate-3")?.gate?.evidence).toBeNull()
    expect(byId.get("gate-2")?.noInput).toBeUndefined()
    expect(byId.get("gate-3")?.noInput?.sentence).toBe(
      "What the gate checked is not shown.",
    )
  })

  it("says what a permission decision, a run and a model request were", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "Bash",
            content: { command: "git push" },
          }),
          traceSpan({
            span_id: "ask-1",
            parent_span_id: "tool-1",
            kind: "other",
            operation: "tool.blocked_on_user",
            end_time: "2026-10-07T12:00:14Z",
            duration_ms: 14_000,
            attributes: {
              "otari.tool.decision": "accept",
              "otari.tool.decision_source": "user_temporary",
            },
          }),
          traceSpan({
            span_id: "run-1",
            parent_span_id: "tool-1",
            kind: "other",
            operation: "tool.execution",
            duration_ms: 96,
          }),
          traceSpan({
            span_id: "llm-9",
            parent_span_id: "req-1",
            kind: "llm",
            model: "claude-haiku-4-5",
            attributes: { "gen_ai.response.finish_reasons": "tool_use" },
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("ask-1")).toMatchObject({ name: "Permission · allowed" })
    expect(byId.get("ask-1")?.explain?.sentence).toBe(
      "Claude Code asked the user whether to run Bash on git push, and they allowed it after 14.00 s.",
    )
    expect(byId.get("run-1")).toMatchObject({ name: "Ran" })
    expect(byId.get("run-1")?.explain?.sentence).toMatch(
      /^Ran for .* and succeeded\.$/,
    )
    expect(byId.get("llm-9")?.explain?.facts).toContainEqual([
      "Stopped because",
      "It asked to use a tool",
    ])
  })

  it("says a tool call that returned an error ran and returned one, not that it succeeded", () => {
    const failed = { "otari.tool.succeeded": false }
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "Bash",
            content: { command: "grep -r nothing" },
            attributes: failed,
          }),
          traceSpan({
            span_id: "run-1",
            parent_span_id: "tool-1",
            kind: "other",
            operation: "tool.execution",
            duration_ms: 96,
            attributes: failed,
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("run-1")?.explain?.sentence).toMatch(
      /^Ran for .* and returned an error\.$/,
    )
    expect(byId.get("tool-1")?.explain?.sentence).toMatch(
      /It ran and returned an error, which the agent read\.$/,
    )
  })

  it("says a model request that errored failed rather than answered", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "llm-1",
            parent_span_id: "req-1",
            kind: "llm",
            model: "claude-haiku-4-5",
            outcome: "error",
          }),
        ],
      }),
    )
    const llm = trace.observations.find((o) => o.id === "llm-1")

    expect(llm?.explain?.sentence).toMatch(/^claude-haiku-4-5 failed/)
  })

  it("names a gate that could not decide but held a tool call as what blocked it", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            tool_name: "Edit",
            outcome: "blocked",
          }),
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "tool-1",
            kind: "guardrail",
            origin: "otlp",
            outcome: "error",
            attributes: {
              "otari.gate.id": "judge-review",
              "otari.gate.outcome": "error",
              "otari.gate.blocked": true,
            },
          }),
          traceSpan({
            span_id: "ask-1",
            parent_span_id: "tool-1",
            kind: "other",
            operation: "tool.blocked_on_user",
          }),
        ],
      }),
    )
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("tool-1")?.statusMessage).toBe(
      "Blocked by judge-review before it ran.",
    )
    expect(byId.get("tool-1:gates")?.name).toBe("Gates · 1 could not decide")
    expect(byId.get("ask-1")?.name).toBe("Permission")
    expect(byId.get("ask-1")?.explain?.sentence).toMatch(
      /did not say what was decided/,
    )
  })

  it("names the user for every user_* decision source Claude Code reports", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        spans: [
          traceSpan({ span_id: "req-1", origin: "otlp" }),
          traceSpan({
            span_id: "tool-1",
            parent_span_id: "req-1",
            kind: "tool",
            origin: "otlp",
            tool_name: "Bash",
            outcome: "blocked",
            attributes: {
              "otari.tool.decision": "reject",
              "otari.tool.decision_source": "user_reject",
            },
          }),
        ],
      }),
    )

    expect(
      trace.observations.find((o) => o.id === "tool-1")?.statusMessage,
    ).toBe("Refused by the user.")
  })

  it("has no gateway report until the spans load", () => {
    expect(toTrace(traceSummary()).gateway).toBeUndefined()
  })

  it("puts each turn's steps under the turn once a session has several", () => {
    const base = traceDetail()
    const detail = traceDetail({
      turns: [
        { ...base.turns[0], step_ids: ["req-1"] },
        {
          ...base.turns[0],
          index: 1,
          state: "failed",
          started_at: "2026-10-07T12:01:00Z",
          step_ids: ["req-2"],
        },
      ],
    })

    const trace = toTrace(traceSummary(), detail)
    const byId = new Map(trace.observations.map((o) => [o.id, o]))

    expect(byId.get("turn-0")).toMatchObject({
      name: "Turn 1",
      level: "DEFAULT",
    })
    expect(byId.get("turn-1")).toMatchObject({
      name: "Turn 2",
      level: "ERROR",
      startMs: 60_000,
    })
    expect(byId.get("turn-0")?.noInput?.sentence).toBe(
      "A turn keeps nothing of its own. Its steps are under it.",
    )
    expect(byId.get("req-1")?.parentObservationId).toBe("turn-0")
    expect(byId.get("req-2")?.parentObservationId).toBe("turn-1")
    expect(byId.get("llm-2")?.parentObservationId).toBe("req-2")
    // The turns carry their steps' tokens too, and are not counted twice.
    expect(summarizeTrace(trace).totalTokens).toBe(12)
  })

  it("keeps an instrumented agent's own span tree", () => {
    const detail = traceDetail({
      turns: [],
      spans: [
        traceSpan({ span_id: "a1", kind: "agent", name: "invoke_agent" }),
        traceSpan({
          span_id: "x1",
          parent_span_id: "a1",
          kind: "tool",
          tool_name: "grep",
          outcome: "error",
          error_class: "timeout",
        }),
      ],
    })

    const [agent, tool] = toTrace(traceSummary(), detail).observations

    expect(agent).toMatchObject({ type: "AGENT", parentObservationId: null })
    expect(tool).toMatchObject({
      type: "TOOL",
      parentObservationId: "a1",
      level: "ERROR",
      statusMessage: "timeout",
    })
  })

  it("is the list row alone, with no observations, before the spans arrive", () => {
    const trace = toTrace(traceSummary({ session_source: "none" }))

    expect(trace).toMatchObject({
      id: traceSummary().trace_id,
      name: "claude-code",
      observations: [],
      gateway: undefined,
    })
  })
})

it("marks an unpriced first choice without requiring a routing move", () => {
  const call = traceSpan({
    kind: "llm",
    origin: "gateway",
    outcome: "ok",
    cost: null,
    attributes: {},
    span_id: "first",
  })
  expect(
    toTrace(traceSummary(), traceDetail({ spans: [call] })).observations.find(
      (o) => o.id === "first",
    )?.noPrice,
  ).toBe(true)
})
