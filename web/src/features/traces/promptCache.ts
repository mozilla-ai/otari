import type { TraceSpan } from "@/client"

import { countedOnce } from "./sessionStats"

/** The chart shows one bar per call up to this count, and groups calls beyond it. */
export const PROMPT_CACHE_MAX_BARS = 50

export type CacheSplitStatus = "valid" | "not-reported" | "invalid"

export interface CacheSplit {
  /** The whole prompt, cache reads included. */
  input: number
  cacheRead: number
  uncached: number
  /** Between 0 and 1. */
  readShare: number
}

export interface PromptCacheCall {
  callNumber: number
  spanId: string
  model?: string
  status: CacheSplitStatus
  split?: CacheSplit
}

export interface PromptCacheGroup {
  index: number
  label: string
  calls: PromptCacheCall[]
  /** Sums across calls with a usable split; null when none reported one. */
  totals: CacheSplit | null
  reported: number
  total: number
  lowest: { callNumber: number; readShare: number } | null
}

export interface PromptCacheData {
  calls: PromptCacheCall[]
  /** Present only when calls exceed PROMPT_CACHE_MAX_BARS. */
  groups: PromptCacheGroup[] | null
  hasUsableSplit: boolean
  truncated: boolean
}

function startTime(span: TraceSpan): number | null {
  if (!span.start_time) return null
  const value = Date.parse(span.start_time)
  return Number.isFinite(value) ? value : null
}

function byCallOrder(a: TraceSpan, b: TraceSpan): number {
  const left = startTime(a)
  const right = startTime(b)
  if (left !== null && right !== null && left !== right) return left - right
  if ((left === null) !== (right === null)) return left === null ? 1 : -1
  return a.span_id.localeCompare(b.span_id)
}

// Cache writes are ignored: OTLP spans from OpenAI-style instrumentation report
// cached reads but carry no write field.
function splitOf(span: TraceSpan): {
  status: CacheSplitStatus
  split?: CacheSplit
} {
  const input = span.input_tokens
  const cacheRead = span.cache_read_tokens
  if (input == null || cacheRead == null) return { status: "not-reported" }
  if (
    !Number.isFinite(input) ||
    !Number.isFinite(cacheRead) ||
    input <= 0 ||
    cacheRead < 0 ||
    cacheRead > input
  ) {
    return { status: "invalid" }
  }
  return {
    status: "valid",
    split: {
      input,
      cacheRead,
      uncached: input - cacheRead,
      readShare: cacheRead / input,
    },
  }
}

/** The usable call with the smallest read share, the earliest on a tie. */
export function lowestReuse(
  calls: readonly PromptCacheCall[],
): PromptCacheCall | null {
  let lowest: PromptCacheCall | null = null
  for (const call of calls) {
    if (!call.split) continue
    if (!lowest?.split || call.split.readShare < lowest.split.readShare) {
      lowest = call
    }
  }
  return lowest
}

function totalsOf(calls: readonly PromptCacheCall[]): {
  totals: CacheSplit | null
  reported: number
  lowest: { callNumber: number; readShare: number } | null
} {
  let input = 0
  let cacheRead = 0
  let reported = 0
  for (const call of calls) {
    if (!call.split) continue
    reported += 1
    input += call.split.input
    cacheRead += call.split.cacheRead
  }
  const lowest = lowestReuse(calls)
  if (reported === 0 || !lowest?.split) {
    return { totals: null, reported: 0, lowest: null }
  }
  return {
    totals: {
      input,
      cacheRead,
      uncached: input - cacheRead,
      readShare: cacheRead / input,
    },
    reported,
    lowest: {
      callNumber: lowest.callNumber,
      readShare: lowest.split.readShare,
    },
  }
}

function groupLabel(calls: readonly PromptCacheCall[]): string {
  const first = calls[0].callNumber
  const last = calls[calls.length - 1].callNumber
  return first === last ? `Call ${first}` : `Calls ${first}–${last}`
}

/** Two instrumentations of one call count once, as in the session stats. */
export function buildPromptCache(
  spans: readonly TraceSpan[],
  { truncated = false }: { truncated?: boolean } = {},
): PromptCacheData {
  const modelSpans = spans.filter((span) => span.kind === "llm")
  const ordered = countedOnce(modelSpans).sort(byCallOrder)
  const calls: PromptCacheCall[] = ordered.map((span, index) => ({
    callNumber: index + 1,
    spanId: span.span_id,
    model: span.model ?? undefined,
    ...splitOf(span),
  }))

  let groups: PromptCacheGroup[] | null = null
  if (calls.length > PROMPT_CACHE_MAX_BARS) {
    const perGroup = Math.ceil(calls.length / PROMPT_CACHE_MAX_BARS)
    groups = []
    for (let start = 0; start < calls.length; start += perGroup) {
      const chunk = calls.slice(start, start + perGroup)
      const tally = totalsOf(chunk)
      groups.push({
        index: groups.length,
        label: groupLabel(chunk),
        calls: chunk,
        totals: tally.totals,
        reported: tally.reported,
        total: chunk.length,
        lowest: tally.lowest,
      })
    }
  }

  return {
    calls,
    groups,
    hasUsableSplit: calls.some((call) => call.status === "valid"),
    truncated,
  }
}
