import { describe, expect, it } from "vitest"
import type { TraceSpan } from "@/client"
import { traceSpan } from "@/tests/traceFixtures"

import { buildPromptCache, labeledCalls, lowestReuse } from "./promptCache"

const base = Date.parse("2026-12-01T00:00:00Z")
const at = (seconds: number) => new Date(base + seconds * 1000).toISOString()

function llm(index: number, overrides: Partial<TraceSpan> = {}): TraceSpan {
  return traceSpan({
    span_id: `llm-${String(index).padStart(4, "0")}`,
    kind: "llm",
    name: "chat",
    model: "model-a",
    start_time: at(index),
    end_time: at(index + 1),
    input_tokens: 100,
    output_tokens: 10,
    cache_read_tokens: 40,
    cache_write_tokens: null,
    ...overrides,
  })
}

describe("buildPromptCache", () => {
  it("omits everything when the trace has no model calls", () => {
    const data = buildPromptCache([
      traceSpan({ span_id: "tool-1", kind: "tool", tool_name: "Read" }),
    ])
    expect(data.calls).toEqual([])
    expect(data.lowest).toBeNull()
    expect(data.hasUsableSplit).toBe(false)
  })

  it("numbers every call in start order, untimed last", () => {
    const timed = Array.from({ length: 48 }, (_, i) => llm(48 - i))
    const untimed = [
      llm(100, { span_id: "z-untimed", start_time: null, end_time: null }),
      llm(101, { span_id: "a-untimed", start_time: null, end_time: null }),
    ]
    const data = buildPromptCache([...untimed, ...timed])

    expect(data.calls).toHaveLength(50)
    expect(data.calls.map((call) => call.spanId).slice(0, 3)).toEqual([
      "llm-0001",
      "llm-0002",
      "llm-0003",
    ])
    expect(data.calls.map((call) => call.spanId).slice(-2)).toEqual([
      "a-untimed",
      "z-untimed",
    ])
    expect(data.calls.map((call) => call.callNumber)).toEqual(
      Array.from({ length: 50 }, (_, i) => i + 1),
    )
  })

  it("breaks equal start times by span id", () => {
    const data = buildPromptCache([
      llm(2, { span_id: "b" }),
      llm(2, { span_id: "a" }),
    ])
    expect(data.calls.map((call) => call.spanId)).toEqual(["a", "b"])
  })

  it("deduplicates duplicated OTLP model spans through countedOnce", () => {
    const shared = {
      kind: "llm",
      name: "chat",
      origin: "otlp" as const,
      request_id: "req-shared",
      start_time: at(1),
      end_time: at(2),
    }
    const data = buildPromptCache([
      llm(1, {
        ...shared,
        span_id: "smaller",
        otel_span_id: "otel-a",
        input_tokens: 100,
        cache_read_tokens: 10,
      }),
      llm(2, {
        ...shared,
        span_id: "richer",
        otel_span_id: "otel-b",
        input_tokens: 500,
        cache_read_tokens: 400,
      }),
    ])

    expect(data.calls).toHaveLength(1)
    expect(data.calls[0].spanId).toBe("richer")
    expect(data.calls[0].callNumber).toBe(1)
  })

  it("splits on reads alone, ignoring cache writes", () => {
    const data = buildPromptCache([
      llm(1, {
        span_id: "write-heavy",
        input_tokens: 100,
        cache_read_tokens: 40,
        cache_write_tokens: 80,
      }),
      llm(2, {
        span_id: "no-write-field",
        input_tokens: 100,
        cache_read_tokens: 25,
        cache_write_tokens: null,
      }),
    ])

    expect(data.calls.map((call) => call.status)).toEqual(["valid", "valid"])
    expect(data.calls[0].split).toEqual({
      input: 100,
      cacheRead: 40,
      uncached: 60,
      readShare: 0.4,
    })
    expect(data.calls[1].split?.uncached).toBe(75)
  })

  it("accepts an explicit zero read but distinguishes missing and inconsistent splits", () => {
    const data = buildPromptCache([
      llm(1, { span_id: "zero-read", input_tokens: 100, cache_read_tokens: 0 }),
      llm(2, { span_id: "missing-read", cache_read_tokens: null }),
      llm(3, { span_id: "missing-input", input_tokens: null }),
      llm(4, { span_id: "zero-input", input_tokens: 0 }),
      llm(5, { span_id: "negative-read", cache_read_tokens: -1 }),
      llm(6, {
        span_id: "read-over-input",
        input_tokens: 100,
        cache_read_tokens: 101,
      }),
      llm(7, {
        span_id: "read-equals-input",
        input_tokens: 100,
        cache_read_tokens: 100,
      }),
    ])

    expect(data.calls.map((call) => [call.spanId, call.status])).toEqual([
      ["zero-read", "valid"],
      ["missing-read", "not-reported"],
      ["missing-input", "not-reported"],
      ["zero-input", "invalid"],
      ["negative-read", "invalid"],
      ["read-over-input", "invalid"],
      ["read-equals-input", "valid"],
    ])
    expect(data.calls[0].split).toEqual({
      input: 100,
      cacheRead: 0,
      uncached: 100,
      readShare: 0,
    })
    expect(data.calls[1].split).toBeUndefined()
    expect(data.calls[3].split).toBeUndefined()
    expect(data.hasUsableSplit).toBe(true)
  })

  it("names the second call lowest when it reads least from cache", () => {
    const data = buildPromptCache([
      llm(1, {
        span_id: "high",
        input_tokens: 90_000,
        cache_read_tokens: 90_000,
      }),
      llm(2, { span_id: "low", input_tokens: 10_000, cache_read_tokens: 0 }),
      llm(3, {
        span_id: "low-tie",
        input_tokens: 10_000,
        cache_read_tokens: 0,
      }),
    ])

    expect(data.lowest?.spanId).toBe("low")
    expect(data.lowest?.callNumber).toBe(2)
  })

  it("finds the lowest-reuse call among usable calls, earliest on ties", () => {
    const calls = buildPromptCache([
      llm(1, { cache_read_tokens: null }),
      llm(2, { span_id: "half", cache_read_tokens: 50 }),
      llm(3, { span_id: "tenth", cache_read_tokens: 10 }),
      llm(4, { span_id: "tenth-later", cache_read_tokens: 10 }),
    ]).calls

    expect(lowestReuse(calls)?.spanId).toBe("tenth")
    expect(lowestReuse(calls.slice(0, 1))).toBeNull()
  })

  it("never treats an unreported call as the lowest, zero-read call", () => {
    const data = buildPromptCache([
      llm(1, { input_tokens: 100, cache_read_tokens: 40 }),
      llm(2, { cache_read_tokens: null }),
      llm(3, { input_tokens: 0 }),
      llm(4, { input_tokens: null }),
    ])

    expect(data.calls.map((call) => call.status)).toEqual([
      "valid",
      "not-reported",
      "invalid",
      "not-reported",
    ])
    expect(data.lowest?.callNumber).toBe(1)
  })

  it("numbers 1,000 calls without grouping them", () => {
    const data = buildPromptCache(
      Array.from({ length: 1_000 }, (_, i) => llm(i + 1)),
    )
    expect(data.calls).toHaveLength(1_000)
    expect(data.calls.at(-1)?.callNumber).toBe(1_000)
  })

  it("keeps truncated traces flagged and returns no usable split when all calls are unavailable", () => {
    const data = buildPromptCache(
      [llm(1, { cache_read_tokens: null }), llm(2, { input_tokens: 0 })],
      { truncated: true },
    )

    expect(data.truncated).toBe(true)
    expect(data.calls).toHaveLength(2)
    expect(data.hasUsableSplit).toBe(false)
    expect(data.lowest).toBeNull()
  })
})

describe("labeledCalls", () => {
  const numbers = (count: number) =>
    Array.from({ length: count }, (_, i) => 401 + i)

  it("labels every call when each label fits its bar", () => {
    expect(labeledCalls(numbers(20), { barWidth: 40 })).toEqual(
      new Set(numbers(20)),
    )
  })

  it("labels the ends and every fifth call when labels do not fit", () => {
    expect([...labeledCalls(numbers(20), { barWidth: 17 })].sort()).toEqual([
      401, 405, 410, 415, 420,
    ])
  })

  it("always labels the marked calls and drops ticks crowding them", () => {
    expect(
      [
        ...labeledCalls(numbers(20), { barWidth: 17, marked: [407, 411] }),
      ].sort(),
    ).toEqual([401, 407, 411, 415, 420])
  })
})
