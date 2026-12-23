import { describe, expect, it } from "vitest"
import type { TraceSpan } from "@/client"
import { traceSpan } from "@/tests/traceFixtures"

import { buildPromptCache, labeledCalls } from "./promptCache"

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
    expect(data.outlier).toBeNull()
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

  // Reads per call out of 100 input tokens; null for a call that failed.
  const session = (reads: (number | null)[], models?: string[]) =>
    buildPromptCache(
      reads.map((read, i) =>
        llm(i + 1, {
          model: models?.[i] ?? "model-a",
          input_tokens: read === null ? null : 100,
          cache_read_tokens: read,
        }),
      ),
    )

  it("names the call that broke reuse, not the cold first call it ties with", () => {
    const data = session([0, 95, 95, 95, 95, 0, 95, 95, 95, 95])
    expect(data.outlier?.callNumber).toBe(6)
  })

  it("names nobody when only the first call missed the cache", () => {
    expect(session([0, 93, 95, 96, 94, 95, 96, 93, 95, 94]).outlier).toBeNull()
  })

  it("names nobody when nothing is cached at all", () => {
    expect(session([0, 0, 0, 0]).outlier).toBeNull()
  })

  it("names nobody for a single call", () => {
    expect(session([0]).outlier).toBeNull()
  })

  it("needs the call 20 points below the typical call", () => {
    expect(session([0, 95, 95, 76, 95]).outlier).toBeNull()
    expect(session([0, 95, 95, 75, 95]).outlier?.callNumber).toBe(4)
  })

  it("compares the call with the median of the other calls", () => {
    expect(session([0, 95, 65]).outlier?.callNumber).toBe(3)
  })

  it("does not round a gap just short of 20 points up to it", () => {
    const reads = [0, 950, 950, 754, 950]
    const data = buildPromptCache(
      reads.map((read, i) =>
        llm(i + 1, { input_tokens: 1000, cache_read_tokens: read }),
      ),
    )
    expect(data.outlier).toBeNull()
  })

  it("skips each model's first call, since every model starts cold", () => {
    const data = session([0, 0, 90, 90, 10], ["a", "b", "a", "b", "a"])
    expect(data.outlier?.callNumber).toBe(5)
  })

  it("treats the call after a failed first call as the cold one", () => {
    expect(session([null, 0, 95, 95, 0]).outlier?.callNumber).toBe(5)
  })

  it("picks the earliest of tied outliers", () => {
    expect(session([0, 95, 10, 95, 10, 95]).outlier?.callNumber).toBe(3)
  })

  it("keeps unreported calls out of the outlier search", () => {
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
    expect(data.outlier).toBeNull()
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
    expect(data.outlier).toBeNull()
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
