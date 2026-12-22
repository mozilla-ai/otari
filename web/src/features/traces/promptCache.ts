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
  lowest: PromptCacheCall | null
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
  const lowest = lowestReuse(calls)
  return {
    calls,
    lowest,
    hasUsableSplit: lowest !== null,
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
