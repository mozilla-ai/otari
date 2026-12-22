import { describe, expect, it } from "vitest"
import type { TraceSpan } from "@/client"
import { traceSpan } from "@/tests/traceFixtures"

import { formatShare } from "./format"
import { buildPromptCache, lowestReuse } from "./promptCache"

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
    expect(data.groups).toBeNull()
    expect(data.hasUsableSplit).toBe(false)
  })

  it("shows one numbered bar per call up to 50, earliest first and untimed last", () => {
    const timed = Array.from({ length: 48 }, (_, i) => llm(48 - i))
    const untimed = [
      llm(100, { span_id: "z-untimed", start_time: null, end_time: null }),
      llm(101, { span_id: "a-untimed", start_time: null, end_time: null }),
    ]
    const data = buildPromptCache([...untimed, ...timed])

    expect(data.calls).toHaveLength(50)
    expect(data.groups).toBeNull()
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

  it("groups 51 calls as 26 chunks with a one-call final group", () => {
    const data = buildPromptCache(
      Array.from({ length: 51 }, (_, i) => llm(i + 1)),
    )

    expect(data.groups).toHaveLength(26)
    expect(data.groups?.slice(0, 2).map((group) => group.label)).toEqual([
      "Calls 1–2",
      "Calls 3–4",
    ])
    expect(data.groups?.slice(-2).map((group) => group.label)).toEqual([
      "Calls 49–50",
      "Call 51",
    ])
    expect(data.groups?.at(-1)?.calls.map((call) => call.callNumber)).toEqual([
      51,
    ])
  })

  it("groups 1,000 calls into 50 groups of 20", () => {
    const data = buildPromptCache(
      Array.from({ length: 1_000 }, (_, i) => llm(i + 1)),
    )

    expect(data.groups).toHaveLength(50)
    expect(data.groups?.every((group) => group.calls.length === 20)).toBe(true)
    const group = data.groups?.[20]
    expect(group?.label).toBe("Calls 401–420")
    expect(group?.calls.map((call) => call.callNumber)).toEqual(
      Array.from({ length: 20 }, (_, i) => 401 + i),
    )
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

  it("weights cache share by input tokens and picks the earliest lowest call", () => {
    const spans = Array.from({ length: 101 }, (_, i) => llm(i + 1))
    spans[0] = llm(1, {
      span_id: "llm-high",
      input_tokens: 90_000,
      cache_read_tokens: 90_000,
    })
    spans[1] = llm(2, {
      span_id: "llm-low",
      input_tokens: 10_000,
      cache_read_tokens: 0,
    })
    spans[2] = llm(3, {
      span_id: "llm-low-tie",
      input_tokens: 10_000,
      cache_read_tokens: 0,
    })
    const group = buildPromptCache(spans).groups?.[0]

    expect(group?.label).toBe("Calls 1–3")
    expect(group?.totals?.input).toBe(110_000)
    expect(group?.totals?.cacheRead).toBe(90_000)
    expect(formatShare(group?.totals?.readShare ?? 0)).toBe("82%")
    expect(formatShare(0.45)).toBe("45%")
    expect(group?.lowest).toEqual({ callNumber: 2, readShare: 0 })
    expect(lowestReuse(group?.calls ?? [])?.spanId).toBe("llm-low")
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

  it("reports coverage and leaves an all-unavailable group without totals", () => {
    const spans = Array.from({ length: 51 }, (_, i) => llm(i + 1))
    spans[1] = llm(2, { cache_read_tokens: null })
    spans[2] = llm(3, { input_tokens: 0 })
    spans[3] = llm(4, { input_tokens: null })
    const data = buildPromptCache(spans)

    expect(data.groups?.[0]).toMatchObject({
      label: "Calls 1–2",
      reported: 1,
    })
    expect(data.groups?.[0].totals?.input).toBe(100)
    expect(data.groups?.[1]).toMatchObject({
      label: "Calls 3–4",
      reported: 0,
      totals: null,
      lowest: null,
    })
    expect(data.hasUsableSplit).toBe(true)
  })

  it("keeps truncated traces flagged and returns no usable split when all calls are unavailable", () => {
    const data = buildPromptCache(
      [llm(1, { cache_read_tokens: null }), llm(2, { input_tokens: 0 })],
      { truncated: true },
    )

    expect(data.truncated).toBe(true)
    expect(data.calls).toHaveLength(2)
    expect(data.hasUsableSplit).toBe(false)
  })
})
