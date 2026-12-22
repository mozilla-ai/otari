import type { TraceSpan } from "@/client"

import { countedOnce } from "./sessionStats"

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

export interface PromptCacheData {
  calls: PromptCacheCall[]
  /** The call that read clearly less from cache than the session's others; null when none did. */
  outlier: PromptCacheCall | null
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

/** How far below the median share a call must read to be named, in share points. */
const OUTLIER_GAP = 0.2

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2
}

/**
 * The earliest call with the smallest read share, if it reads at least
 * OUTLIER_GAP below the median. Each model's first usable call is left out:
 * caches are per model, so that call had nothing to read yet.
 */
export function cacheOutlier(
  calls: readonly PromptCacheCall[],
): PromptCacheCall | null {
  const warmed = new Set<string>()
  const eligible: (PromptCacheCall & { split: CacheSplit })[] = []
  for (const call of calls) {
    if (!call.split) continue
    const model = call.model ?? ""
    if (!warmed.has(model)) {
      warmed.add(model)
      continue
    }
    eligible.push({ ...call, split: call.split })
  }
  if (eligible.length === 0) return null
  let lowest = eligible[0]
  for (const call of eligible) {
    if (call.split.readShare < lowest.split.readShare) lowest = call
  }
  const typical = median(eligible.map((call) => call.split.readShare))
  // Rounded to whole points so float error cannot decide a call on the line.
  const gap = Math.round((typical - lowest.split.readShare) * 100)
  if (gap < OUTLIER_GAP * 100) return null
  return calls.find((call) => call.spanId === lowest.spanId) ?? null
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
  return {
    calls,
    outlier: cacheOutlier(calls),
    hasUsableSplit: calls.some((call) => call.split),
    truncated,
  }
}

// The mono caption runs about 8px a digit at 13px.
const labelWidth = (callNumber: number) => String(callNumber).length * 8 + 4

/**
 * The call numbers to print under bars `barWidth` wide: all of them when they
 * fit, otherwise the marked calls, the ends and every fifth, dropping any that
 * would crowd one already placed.
 */
export function labeledCalls(
  callNumbers: readonly number[],
  { barWidth, marked = [] }: { barWidth: number; marked?: readonly number[] },
): Set<number> {
  const widest = labelWidth(Math.max(0, ...callNumbers))
  if (barWidth >= widest) return new Set(callNumbers)
  const gap = Math.ceil((widest + 8) / Math.max(barWidth, 1))
  const shown = new Set(marked.filter((n) => callNumbers.includes(n)))
  const candidates = [
    callNumbers[0],
    callNumbers.at(-1),
    ...callNumbers.filter((n) => n % 5 === 0),
  ]
  for (const n of candidates) {
    if (n === undefined || shown.has(n)) continue
    if ([...shown].every((placed) => Math.abs(placed - n) >= gap)) shown.add(n)
  }
  return shown
}
