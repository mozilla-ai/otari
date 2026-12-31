import type { TraceDetail, TraceSpan } from "@/client"
import { formatMoney } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"

// How each served request relates to the offering its plan put first. The
// gateway marks a request only when leaving the first choice cost more, or when
// nobody can say it did not (another model, or a side with no price), so a
// cheaper detour reads as nothing here.

export type RoutingMove = "fallback" | "pinned" | "routed"

export const ROUTING_MOVES: readonly RoutingMove[] = [
  "fallback",
  "pinned",
  "routed",
]

export interface SpanRouting {
  move: RoutingMove
  /** The first choice as `instance:model`. */
  firstChoice: string | null
  /** The request's tokens at the first choice's rates; same model only. */
  firstChoiceCost: number | null
  /** What it cost over the first choice; null where either side has no price. */
  extra: number | null
}

export interface OfferingRates {
  input: number
  output: number
  cacheRead: number | null
}

function isMove(value: unknown): value is RoutingMove {
  return ROUTING_MOVES.includes(value as RoutingMove)
}

function number(span: TraceSpan, key: string): number | null {
  const value = span.attributes[key]
  return typeof value === "number" && Number.isFinite(value) ? value : null
}

export function firstChoiceOf(span: TraceSpan): string | null {
  const value = span.attributes["otari.routing.first_choice"]
  return typeof value === "string" ? value : null
}

export function firstChoiceCostOf(span: TraceSpan): number | null {
  return number(span, "otari.routing.first_choice_cost")
}

export function spanRouting(span: TraceSpan): SpanRouting | null {
  const move = span.attributes["otari.routing.move"]
  if (!isMove(move)) return null
  const firstChoiceCost = firstChoiceCostOf(span)
  return {
    move,
    firstChoice: firstChoiceOf(span),
    firstChoiceCost,
    extra:
      span.cost != null && firstChoiceCost != null
        ? span.cost - firstChoiceCost
        : null,
  }
}

function rates(span: TraceSpan, prefix: string): OfferingRates | null {
  const input = number(span, `${prefix}.input`)
  const output = number(span, `${prefix}.output`)
  if (input === null || output === null) return null
  return { input, output, cacheRead: number(span, `${prefix}.cache_read`) }
}

/** The rates the serving offering was listed at when the request was routed. */
export function servedRates(span: TraceSpan): OfferingRates | null {
  return rates(span, "otari.routing.rate")
}

export function firstChoiceRates(span: TraceSpan): OfferingRates | null {
  return rates(span, "otari.routing.first_choice.rate")
}

/** The provider's name in an `instance:model` selector. */
export function offeringProvider(selector: string): string {
  return providerDisplayName(selector.split(":")[0] ?? selector)
}

export function providerOf(span: TraceSpan): string | null {
  return span.provider ? providerDisplayName(span.provider) : null
}

function at(span: TraceSpan): string {
  return span.start_time ?? span.end_time ?? ""
}

/** The gateway's model requests that answered, in the order they started. */
export function servedCalls(detail: TraceDetail): TraceSpan[] {
  return detail.spans
    .filter(
      (span) =>
        span.origin === "gateway" &&
        span.kind === "llm" &&
        span.outcome === "ok",
    )
    .sort((a, b) => at(a).localeCompare(at(b)))
}

/** Each request's place in the session, from 1, by when its first call started. */
export function requestNumbers(detail: TraceDetail): Map<string, number> {
  const numbers = new Map<string, number>()
  const calls = detail.spans
    .filter((span) => span.origin === "gateway" && span.kind === "llm")
    .sort((a, b) => at(a).localeCompare(at(b)))
  for (const span of calls) {
    if (span.request_id && !numbers.has(span.request_id)) {
      numbers.set(span.request_id, numbers.size + 1)
    }
  }
  return numbers
}

export interface ServedByRow {
  provider: string
  isFirstChoice: boolean
  requests: number
  /** What the priced requests cost. */
  cost: number
  /** Requests with no price on file, left out of `cost`. */
  unpriced: number
  /**
   * The same tokens at the first choice's rates; null on the first choice's
   * row, or if any request in the row has no figure.
   */
  atFirstChoice: number | null
}

export interface RequestTally {
  requests: number
  /** Every call to a provider, failed ones included. */
  attempts: number
  /** Requests a provider answered. */
  served: number
  /** Requests ending in a refusal (HTTP 402 or 403). */
  refused: number
  cancelled: number
  /** Requests ending in a failure. */
  failed: number
  /** Whether an unanswered request was charged anything. */
  unservedCharged: boolean
  /** Served requests answered after an earlier attempt failed. */
  recovered: number
  /** Who answered the served requests, most first. */
  answeredBy: { provider: string; requests: number }[]
}

const REFUSALS = new Set(["status_402", "status_403"])

// A successful provider call can precede a failure in settlement or response handling.
export function gatewayOutcome(
  spans: readonly TraceSpan[],
  requestId: string | null,
) {
  if (!requestId) return "unknown"
  return (
    spans.find(
      (span) =>
        span.origin === "gateway" &&
        span.kind === "step" &&
        (span.request_id ?? span.span_id) === requestId,
    )?.outcome ?? "unknown"
  )
}

export function requestTally(detail: TraceDetail): RequestTally {
  const groups = new Map<string, TraceSpan[]>()
  for (const span of detail.spans) {
    if (span.origin !== "gateway" || span.kind !== "llm") continue
    const key = span.request_id ?? span.span_id
    groups.set(key, [...(groups.get(key) ?? []), span])
  }
  const answered = new Map<string, number>()
  let attempts = 0
  let cancelled = 0
  let failed = 0
  let served = 0
  let refused = 0
  let unservedCharged = false
  let recovered = 0
  const outcomes = new Map(
    detail.spans
      .filter((span) => span.origin === "gateway" && span.kind === "step")
      .map((span) => [span.request_id ?? span.span_id, span.outcome]),
  )
  for (const [id, attemptsOf] of groups) {
    attempts += attemptsOf.length
    const ok = attemptsOf.find((span) => span.outcome === "ok")
    if (!ok) {
      if (attemptsOf.some((span) => (span.cost ?? 0) > 0))
        unservedCharged = true
      if (attemptsOf.some((span) => span.outcome === "cancelled")) {
        cancelled += 1
        continue
      }
      const terminal = attemptsOf.find(
        (span) => !span.recovered && span.outcome === "error",
      )
      if (terminal) {
        if (REFUSALS.has(terminal.error_class ?? "")) refused += 1
        else failed += 1
      }
      continue
    }
    const retried = attemptsOf.some((span) => span.recovered)
    const outcome = outcomes.get(id)
    if ((retried || outcome) && outcome !== "ok") {
      if (attemptsOf.some((span) => (span.cost ?? 0) > 0))
        unservedCharged = true
      if (outcome === "cancelled") cancelled++
      else if (outcome === "error" || outcome === "blocked") failed++
      continue
    }
    served += 1
    if (retried) recovered += 1
    const provider = providerOf(ok) ?? "Unknown provider"
    answered.set(provider, (answered.get(provider) ?? 0) + 1)
  }
  return {
    requests: groups.size,
    attempts,
    served,
    refused,
    failed,
    cancelled,
    unservedCharged,
    recovered,
    answeredBy: [...answered]
      .map(([provider, requests]) => ({ provider, requests }))
      .sort((a, b) => b.requests - a.requests),
  }
}

export interface ServedBy {
  tally: RequestTally
  /** The first choice's provider, when any request recorded it. */
  firstChoice: string | null
  rows: ServedByRow[]
  /** What the marked requests cost over the first choice's rates, where both sides are priced. */
  extra: number
  /** Whether any marked request could be priced against the first choice. */
  hasExtra: boolean
  counts: Record<RoutingMove, number>
  unpriced: number
  /** A marked request ran on a different model from its first choice. */
  crossModel: boolean
  recoveredUnitCost: number | null
  /** Every answered request was served by one provider; null when there were several. */
  onlyProvider: string | null
}

export function servedBy(detail: TraceDetail): ServedBy | null {
  const tally = requestTally(detail)
  if (tally.requests === 0) return null
  const calls = servedCalls(detail)
  const choices = new Set(
    calls.flatMap((span) => {
      const selector = firstChoiceOf(span)
      return selector ? [offeringProvider(selector)] : []
    }),
  )
  const firstChoice = choices.size === 1 ? [...choices][0] : null
  const rows = new Map<string, ServedByRow>()
  const counts: Record<RoutingMove, number> = {
    fallback: 0,
    pinned: 0,
    routed: 0,
  }
  let extra = 0
  let hasExtra = false
  let unpriced = 0
  let crossModel = false
  for (const span of calls) {
    const provider = providerOf(span) ?? "Unknown provider"
    const row = rows.get(provider) ?? {
      provider,
      isFirstChoice: provider === firstChoice,
      requests: 0,
      cost: 0,
      unpriced: 0,
      atFirstChoice: null,
    }
    row.requests += 1
    if (span.cost == null) {
      row.unpriced += 1
      unpriced += 1
    } else {
      row.cost += span.cost
    }
    const atFirst = firstChoiceCostOf(span)
    if (
      atFirst !== null &&
      !row.isFirstChoice &&
      (row.requests === 1 || row.atFirstChoice !== null)
    ) {
      row.atFirstChoice = (row.atFirstChoice ?? 0) + atFirst
    } else {
      row.atFirstChoice = null
    }
    rows.set(provider, row)
    const routing = spanRouting(span)
    if (routing) {
      counts[routing.move] += 1
      const planned = routing.firstChoice?.split(":").slice(1).join(":")
      if (planned && span.model && planned !== span.model) crossModel = true
      if (routing.extra !== null) {
        extra += routing.extra
        hasExtra = true
      }
    }
  }
  const ordered = [...rows.values()].sort(
    (a, b) => Number(b.isFirstChoice) - Number(a.isFirstChoice),
  )
  return {
    tally,
    firstChoice,
    rows: ordered,
    extra,
    hasExtra,
    counts,
    unpriced,
    crossModel,
    recoveredUnitCost:
      tally.recovered > 1 &&
      tally.recovered === calls.length &&
      calls.every((call) => call.cost === calls[0].cost)
        ? (calls[0].cost ?? null)
        : null,
    onlyProvider: ordered.length === 1 ? ordered[0].provider : null,
  }
}

/** A difference over the first choice, in the one money format Traces uses. */
export function formatExtra(value: number): string {
  return `+${formatMoney(value)}`
}

/** What a screen reader hears for a difference, since "+$" alone says nothing aloud. */
export function extraLabel(value: number, firstChoice: string | null): string {
  const amount = formatMoney(value).replace("$", "")
  return `${amount} dollars over ${firstChoice ? `${firstChoice}'s` : "the first choice's"} rates`
}
