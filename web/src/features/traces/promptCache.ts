import type { TraceSpan } from "@/client"

import { countedOnce } from "./sessionStats"

/** The chart shows one bar per call up to this count, and groups calls beyond it. */
export const PROMPT_CACHE_MAX_BARS = 50

export type CacheSplitStatus = "valid" | "not-reported" | "invalid"

export interface CacheSplit {
  input: number
  fresh: number
  cacheRead: number
  cacheWrite: number
  /** The share of this input read from the cache, between 0 and 1. */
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

function splitOf(span: TraceSpan): {
  status: CacheSplitStatus
  split?: CacheSplit
} {
  const input = span.input_tokens
  const cacheRead = span.cache_read_tokens
  const cacheWrite = span.cache_write_tokens
  if (input == null || cacheRead == null || cacheWrite == null) {
    return { status: "not-reported" }
  }
  if (
    !Number.isFinite(input) ||
    !Number.isFinite(cacheRead) ||
    !Number.isFinite(cacheWrite) ||
    input <= 0 ||
    cacheRead < 0 ||
    cacheWrite < 0 ||
    cacheRead + cacheWrite > input
  ) {
    return { status: "invalid" }
  }
  return {
    status: "valid",
    split: {
      input,
      fresh: input - cacheRead - cacheWrite,
      cacheRead,
      cacheWrite,
      readShare: cacheRead / input,
    },
  }
}

function totalsOf(calls: readonly PromptCacheCall[]): {
  totals: CacheSplit | null
  reported: number
  lowest: { callNumber: number; readShare: number } | null
} {
  let input = 0
  let fresh = 0
  let cacheRead = 0
  let cacheWrite = 0
  let reported = 0
  let lowest: { callNumber: number; readShare: number } | null = null
  for (const call of calls) {
    if (!call.split) continue
    reported += 1
    input += call.split.input
    fresh += call.split.fresh
    cacheRead += call.split.cacheRead
    cacheWrite += call.split.cacheWrite
    if (!lowest || call.split.readShare < lowest.readShare) {
      lowest = {
        callNumber: call.callNumber,
        readShare: call.split.readShare,
      }
    }
  }
  if (reported === 0) {
    return { totals: null, reported: 0, lowest: null }
  }
  return {
    totals: {
      input,
      fresh,
      cacheRead,
      cacheWrite,
      readShare: cacheRead / input,
    },
    reported,
    lowest,
  }
}

function groupLabel(calls: readonly PromptCacheCall[]): string {
  const first = calls[0].callNumber
  const last = calls[calls.length - 1].callNumber
  return first === last ? `Call ${first}` : `Calls ${first}–${last}`
}

/**
 * Prompt cache breakdowns for a trace's model calls. Calls are de-duplicated
 * with the same rule as SessionStats so two instrumentations of one call do
 * not become two bars.
 */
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
