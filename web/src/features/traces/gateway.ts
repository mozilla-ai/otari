import type { TraceDetail, TraceSpan } from "@/client"
import type { ChipTone } from "@/design-system/indicators/Chip"
import { formatMoney } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import {
  classifyFailure,
  type Failure,
  type FailureAction,
  type FailureFacts,
  plural,
  statusOf,
} from "./failure"
import {
  firstChoiceCostOf,
  firstChoiceRates,
  gatewayOutcome,
  type OfferingRates,
  offeringProvider,
  type RoutingMove,
  requestNumbers,
  servedRates,
  spanRouting,
} from "./routing"

// What the gateway decided in a session, as opposed to what the agent did: its
// guardrail verdicts, the fallbacks and model switches routing made, and the
// MCP servers it could not reach. Only spans the gateway recorded say any of
// this, so an instrumented agent's own spans never produce an event.

export type GuardrailVerdict =
  | "passed"
  | "blocked"
  | "flagged"
  | "refused"
  | "unchecked"

// A gate a coding agent's hook checked says its own verdict, and whether it
// stopped the agent; null for any other guardrail span.
export function gateVerdict(span: TraceSpan): GuardrailVerdict | null {
  const outcome = span.attributes["otari.gate.outcome"]
  if (typeof outcome !== "string") return null
  const stopped = span.attributes["otari.gate.blocked"] === true
  if (outcome === "pass") return "passed"
  if (outcome === "fail") return stopped ? "blocked" : "flagged"
  return stopped ? "refused" : "unchecked"
}

// A flag stops the request only in block mode, and a check that could not run
// stops it only when the guardrail fails closed. Neither setting is recorded on
// the span, so the step it ran under says which happened.
export function guardrailVerdict(
  span: TraceSpan,
  step: TraceSpan | undefined,
): GuardrailVerdict {
  const gate = gateVerdict(span)
  if (gate) return gate
  if (span.outcome !== "error") return "passed"
  const stopped = step?.outcome === "error"
  if (span.error_class === "guardrail_unavailable") {
    return stopped ? "refused" : "unchecked"
  }
  const mode = span.attributes["otari.guardrail.mode"]
  return mode === "monitor" || (mode === undefined && !stopped)
    ? "flagged"
    : "blocked"
}

export function guardrailProfile(span: TraceSpan): string | null {
  const profile = span.attributes["otari.guardrail.profile"]
  return typeof profile === "string" ? profile : null
}

export function mcpServer(span: TraceSpan): string | null {
  const server = span.attributes["otari.mcp.server"]
  return typeof server === "string" ? server : null
}

export interface RateRow {
  provider: string
  input: number
  cacheRead: number | null
  output: number
  /** This request at the row's rates; null where it cannot be priced. */
  thisRequest: number | null
  /** The attempt failed, so nothing was charged. */
  isUncharged: boolean
}

export interface GatewayEvent {
  /** The span the event is about, selected in the tree when the row is picked. */
  spanId: string
  /** A fallback opens the answer but copies the attempt that failed. */
  failureSpanId?: string
  at: string | null
  word: string
  tone: ChipTone
  title: string
  detail: string
  /** What the requests it covers cost over the first choice's rates. */
  extra?: number
  /** The first choice's provider, which a difference is measured against. */
  firstChoice?: string | null
  /** The request or requests it covers, as the link names them ("request 3"). */
  requests?: string
  /** Both offerings' rates per million tokens, for a fallback. */
  rates?: RateRow[]
  /** What the rates table means, under it. */
  ratesNote?: string
  /** Where the reader fixes it, when Otari knows. */
  action?: FailureAction
  /** How many identical events this row stands for. */
  count?: number
  /** Events with the same key are the same thing happening again. */
  groupKey?: string
  answerCost?: number | null
}

function at(span: TraceSpan): string | null {
  return span.start_time ?? span.end_time
}

function byStart(a: TraceSpan, b: TraceSpan): number {
  return (at(a) ?? "").localeCompare(at(b) ?? "")
}

export function failureLabel(errorClass: string | null): string {
  if (!errorClass) return "error"
  const status = /^status_(\d{3})$/.exec(errorClass)
  if (status) return `HTTP ${status[1]}`
  return errorClass.replaceAll("_", " ")
}

function modelName(span: TraceSpan): string {
  return span.model ?? "the model"
}

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

function guardrailEvent(
  span: TraceSpan,
  step: TraceSpan | undefined,
): GatewayEvent | null {
  const profile = guardrailProfile(span)
  const name = profile ? `the ${profile} guardrail` : "a guardrail"
  const base = { spanId: span.span_id, at: at(span) }
  switch (guardrailVerdict(span, step)) {
    case "passed":
      return null
    case "blocked":
      return {
        ...base,
        word: "Blocked",
        tone: "danger",
        title: `Blocked by ${name}`,
        detail: "Refused before it reached a model.",
      }
    case "flagged":
      return {
        ...base,
        word: "Flagged",
        tone: "warning",
        title: `Flagged by ${name}`,
        detail: "Monitor mode, so the request still went through.",
      }
    case "refused":
      return {
        ...base,
        word: "Unavailable",
        tone: "danger",
        title: `${capitalize(name)} could not run`,
        detail: "It fails closed, so the request was refused.",
      }
    case "unchecked":
      return {
        ...base,
        word: "Unavailable",
        tone: "warning",
        title: `${capitalize(name)} could not run`,
        detail: "The request went through unchecked.",
      }
  }
}

export type LaterCalls = {
  terminalOutcome: "error" | "cancelled" | undefined
  // The first later call of the request that answered.
  answer: TraceSpan | undefined
  // The first later call of the request, whatever its outcome.
  next: TraceSpan | undefined
  // Whether every later call failed, and `next` is the request's final call.
  last: boolean
}

function byEnd(a: TraceSpan, b: TraceSpan): number {
  return (a.end_time ?? "").localeCompare(b.end_time ?? "")
}

// What routing did after a recovered attempt, read from the request's other
// gateway calls: the backend marks every attempt it moved on from as recovered,
// whether or not a later candidate answered. A call that starts at the same
// instant is later when it ends later, or else when it comes later in `spans`.
export function laterCalls(
  span: TraceSpan,
  spans: readonly TraceSpan[],
): LaterCalls {
  if (!span.request_id)
    return {
      answer: undefined,
      next: undefined,
      last: false,
      terminalOutcome: undefined,
    }
  const own = spans.indexOf(span)
  const later = spans
    .map((other, index) => ({ other, index }))
    .filter(
      ({ other, index }) =>
        other !== span &&
        other.origin === "gateway" &&
        other.kind === "llm" &&
        other.request_id === span.request_id &&
        (byStart(other, span) || byEnd(other, span) || index - own) > 0,
    )
    .sort(
      (a, b) =>
        byStart(a.other, b.other) ||
        byEnd(a.other, b.other) ||
        a.index - b.index,
    )
    .map(({ other }) => other)
  const terminal = later.findLast(
    (other) =>
      !other.recovered &&
      (other.outcome === "cancelled" || other.outcome === "error"),
  )?.outcome
  return {
    terminalOutcome:
      terminal === "cancelled" || terminal === "error" ? terminal : undefined,
    answer: later.find((other) => other.outcome === "ok"),
    next: later[0],
    // A recovered next call is not the request's end, even when the call routing
    // moved on to is missing from the trace.
    last:
      later.length === 1 && later[0].outcome === "error" && !later[0].recovered,
  }
}

// What Otari recorded of a gateway call that failed or that the client cut:
// undefined for any other span.
export function failureFactsOf(
  span: TraceSpan,
  spans: readonly TraceSpan[],
): FailureFacts | undefined {
  if (span.kind !== "llm" || span.origin !== "gateway") return undefined
  if (span.outcome !== "error" && span.outcome !== "cancelled") return undefined
  const later = span.recovered ? laterCalls(span, spans) : undefined
  const answer = later?.answer
  const outcome = answer ? gatewayOutcome(spans, span.request_id) : undefined
  return {
    ...(outcome && outcome !== "ok" ? { gatewayOutcome: outcome } : {}),
    ...(later && !answer && later.terminalOutcome !== "error"
      ? { retryOutcome: later.terminalOutcome ?? "unknown" }
      : {}),
    statusCode: statusOf(span.error_class),
    errorCode: span.error_code ?? null,
    errorReason: span.error_reason ?? null,
    provider: span.provider,
    model: span.model,
    isCancelled: span.outcome === "cancelled",
    answer: answer
      ? { provider: answer.provider, cost: answer.cost ?? null }
      : undefined,
    cost: span.cost ?? null,
  }
}

/** The chip a failed call wears in the tree and the timeline. */
export function failureChip(facts: FailureFacts): {
  label: string
  tone: ChipTone
} {
  const failure = classifyFailure(facts, true)
  return {
    label: failure.short,
    tone: failure.tone,
  }
}

export function gatewayEvents(detail: TraceDetail): GatewayEvent[] {
  const spans = detail.spans.filter((span) => span.origin === "gateway")
  const byId = new Map(spans.map((span) => [span.span_id, span]))
  const calls = spans.filter((span) => span.kind === "llm").sort(byStart)
  const events: GatewayEvent[] = []

  for (const span of spans) {
    if (span.kind === "guardrail") {
      const event = guardrailEvent(
        span,
        span.parent_span_id ? byId.get(span.parent_span_id) : undefined,
      )
      if (event) events.push(event)
    }
    if (span.kind === "mcp_connect" && span.outcome === "error") {
      events.push({
        spanId: span.span_id,
        at: at(span),
        word: "Unreachable",
        tone: "danger",
        title: `Could not reach ${mcpServer(span) ? `the ${mcpServer(span)} MCP server` : "an MCP server"}`,
        detail: "Connecting or listing its tools failed.",
      })
    }
  }

  const numbers = requestNumbers(detail)
  const requestWord = (span: TraceSpan | undefined) => {
    const n = span?.request_id ? numbers.get(span.request_id) : undefined
    return n === undefined ? undefined : `request ${n}`
  }
  const fellBack = new Set<string>()
  // The fallback that answered each request, so a session that goes back to its
  // first choice says so there rather than as a switch of its own.
  const fallbackAnswers = new Map<
    string,
    { event: GatewayEvent; first: TraceSpan }
  >()
  const recoveredByRequest = new Map<string, TraceSpan[]>()
  for (const span of calls) {
    if (!span.recovered) continue
    const key = span.request_id ?? span.span_id
    recoveredByRequest.set(key, [...(recoveredByRequest.get(key) ?? []), span])
  }
  for (const group of recoveredByRequest.values()) {
    const [first] = group
    if (first.request_id) fellBack.add(first.request_id)
    const { answer } = laterCalls(group[group.length - 1], calls)
    if (answer) {
      const event = fallbackEvent(
        first,
        answer,
        failureLabel(first.error_class),
        requestWord(answer),
        failedVerb(first, calls),
      )
      if (group.length > 1) {
        const who = (span: TraceSpan) =>
          span.provider === answer.provider
            ? modelName(span)
            : (providerOf(span) ?? modelName(span))
        const by = group.some((span) => span.provider === answer.provider)
          ? modelName(answer)
          : (providerOf(answer) ?? modelName(answer))
        const cost =
          answer.cost == null ? "" : ` for ${formatMoney(answer.cost)}`
        event.title = `${group.length} attempts failed before ${by} answered`
        event.detail = `${group.map((span) => `${who(span)} ${failedVerb(span, calls)}`).join(", ")}. ${by} answered${cost}.`
      } else if (
        first.model === answer.model &&
        first.provider !== answer.provider &&
        !event.rates &&
        event.extra === undefined
      ) {
        const from = providerOf(first) ?? modelName(first)
        const to = providerOf(answer) ?? modelName(answer)
        event.answerCost = answer.cost ?? null
        event.groupKey = JSON.stringify([
          from,
          to,
          first.model,
          first.error_class,
        ])
        event.title = `${from} ${failedVerb(first, calls)}, ${to} answered`
      }
      const outcome = gatewayOutcome(spans, first.request_id)
      if (outcome !== "ok") {
        event.groupKey = undefined
        event.tone =
          outcome === "error" || outcome === "blocked" ? "danger" : "warning"
        event.title +=
          outcome === "unknown"
            ? ". Gateway completion unknown"
            : outcome === "cancelled"
              ? ". Client disconnected"
              : ". Gateway request failed"
      }
      events.push(event)
      fallbackAnswers.set(answer.span_id, { event, first })
      continue
    }
    for (const span of group) {
      const { next, last } = laterCalls(span, calls)
      const failed = failureLabel(span.error_class)
      if (next?.outcome === "error") {
        events.push({
          spanId: span.span_id,
          at: at(span),
          word: "Fallback",
          tone: "danger",
          title: `${modelName(span)} failed, ${modelName(next)} failed too`,
          detail: `Failed with ${failed}. Routing tried ${modelName(next)}, which failed with ${failureLabel(next.error_class)}.${last ? " No candidate answered, so the request failed." : ""}`,
        })
      } else {
        events.push({
          spanId: span.span_id,
          at: at(span),
          word: "Fallback",
          tone: "warning",
          title: `${modelName(span)} failed`,
          detail: `Failed with ${failed}. Routing tried the next candidate.`,
        })
      }
    }
  }

  // A failure nothing recovered, once per kind: refused for want of funds,
  // rejected, cut by the client. A fallback describes the earlier attempt.
  const unrecovered = new Map<
    string,
    { spans: TraceSpan[]; failure: Failure }
  >()
  for (const span of calls) {
    if (span.recovered) continue
    const facts = failureFactsOf(span, calls)
    if (!facts) continue
    const failure = classifyFailure(facts, true)
    const key = `${failure.kind}|${failure.title}`
    const held = unrecovered.get(key)
    if (held) held.spans.push(span)
    else unrecovered.set(key, { spans: [span], failure })
  }
  for (const { spans: failed, failure } of unrecovered.values()) {
    const count = plural(failed.length, "request")
    events.push({
      spanId: failed[0].span_id,
      at: at(failed[0]),
      word: failure.short,
      tone: failure.tone,
      title:
        failure.kind === "disconnected"
          ? `Disconnected, ${count} cut short`
          : `${failure.title}, ${count} ${failure.isOtariRefusal ? "refused" : "failed"}`,
      detail: failure.copy,
      action: failure.action ?? undefined,
    })
  }

  events.push(...stayEvents(calls, requestWord))

  // A switch is read between the calls that answered, so a fallback's failed
  // attempt never counts as the model the session was on.
  let previous: TraceSpan | null = null
  for (const span of calls) {
    if (span.outcome !== "ok" || !span.model) continue
    const returned = previous
      ? fallbackAnswers.get(previous.span_id)
      : undefined
    const moved =
      spanRouting(span) !== null ||
      (span.request_id !== null && fellBack.has(span.request_id))
    if (
      previous?.model &&
      (previous.model !== span.model || previous.provider !== span.provider) &&
      returned &&
      returned.first.provider === span.provider &&
      returned.first.model === span.model
    ) {
      returned.event.detail += ` The next request went back to ${previous.model === span.model ? (providerOf(span) ?? span.model) : span.model}.`
    } else if (
      previous?.model &&
      !moved &&
      (previous.model !== span.model || previous.provider !== span.provider)
    ) {
      const sameModel = previous.model === span.model
      const policy = span.attributes["otari.routing.policy"]
      const reason = span.attributes["otari.routing.selection_reason"]
      const why =
        span.request_id && fellBack.has(span.request_id)
          ? "A fallback moved the session. "
          : typeof policy === "string"
            ? `Routing policy ${policy} chose it${typeof reason === "string" ? ` (${reason.replaceAll("_", " ")})` : ""}. `
            : ""
      events.push({
        spanId: span.span_id,
        at: at(span),
        word: "Switched",
        tone: "info",
        title: sameModel
          ? `${span.model} moved from ${previous.provider ?? "one provider"} to ${span.provider ?? "another"}`
          : `Switched from ${previous.model} to ${span.model}`,
        detail: `${why}The prompt cache built on ${previous.model}${sameModel && previous.provider ? ` at ${previous.provider}` : ""} does not carry over.`,
      })
    }
    previous = span
  }

  return groupRepeats(
    events.sort((a, b) => (a.at ?? "").localeCompare(b.at ?? "")),
  )
}

// The same fallback, answered by the same provider, is one row with a count:
// "Verda rate-limited 12 times, Fireworks answered each time".
function groupRepeats(events: GatewayEvent[]): GatewayEvent[] {
  const seen = new Map<
    string,
    { event: GatewayEvent; costs: (number | null)[] }
  >()
  const out: GatewayEvent[] = []
  for (const event of events) {
    const held = event.groupKey ? seen.get(event.groupKey) : undefined
    if (held) {
      held.costs.push(event.answerCost ?? null)
      continue
    }
    const entry = { event: { ...event }, costs: [event.answerCost ?? null] }
    if (event.groupKey) seen.set(event.groupKey, entry)
    out.push(entry.event)
  }
  for (const { event, costs } of seen.values()) {
    const count = costs.length
    if (count < 2) continue
    const [failed, answered] = event.title.split(", ")
    event.title = `${failed} ${count} times, ${answered} each time`
    event.count = count
    const priced = costs.filter((cost) => cost !== null)
    const total = formatMoney(priced.reduce((sum, cost) => sum + cost, 0))
    const [first] = priced
    const price =
      priced.length !== count
        ? priced.length
          ? `${total} for ${priced.length} priced, ${count - priced.length} unpriced`
          : "no price on file"
        : priced.every((cost) => cost === first)
          ? `${formatMoney(first)} each, ${total} total`
          : `${total} total`
    event.detail = `${answered} ${count} requests (${price}).`
  }
  return out
}

function failedVerb(span: TraceSpan, calls: readonly TraceSpan[]): string {
  const facts = failureFactsOf(span, calls)
  if (!facts) return "failed"
  const kind = classifyFailure(facts, true).kind
  return kind === "rate_limited"
    ? "rate-limited"
    : kind === "rejected"
      ? "rejected the request"
      : "failed"
}

function providerOf(span: TraceSpan): string | null {
  return span.provider ? providerDisplayName(span.provider) : null
}

function rateRow(
  provider: string,
  rates: OfferingRates | null,
  thisRequest: number | null,
  isUncharged: boolean,
): RateRow | null {
  return rates ? { provider, ...rates, thisRequest, isUncharged } : null
}

// A fallback names providers when the model stayed the same, and models when
// it did not; only the same model gets a "would have cost" figure.
function fallbackEvent(
  failed: TraceSpan,
  answer: TraceSpan,
  failure: string,
  requests: string | undefined,
  verb: string,
): GatewayEvent {
  const routing = spanRouting(answer)
  // A catalog model can carry a different id at each provider; a figure at the
  // first choice's rates is only ever recorded for one model.
  const sameModel =
    failed.model === answer.model || firstChoiceCostOf(answer) !== null
  const from = providerOf(failed) ?? modelName(failed)
  const to = providerOf(answer) ?? modelName(answer)
  const firstChoice = firstChoiceOf(answer)
  const firstRates = firstChoiceRates(answer)
  const firstCost = firstChoiceCostOf(answer)
  const rows = [
    rateRow(
      firstChoice ?? from,
      firstRates,
      sameModel ? firstCost : null,
      true,
    ),
    rateRow(to, servedRates(answer), answer.cost ?? null, false),
  ].filter((row) => row !== null)
  const policy = answer.attributes["otari.routing.policy"]
  return {
    spanId: answer.span_id,
    failureSpanId: failed.span_id,
    at: at(failed),
    word: "Fallback",
    tone: "warning",
    title: sameModel
      ? `${from} ${verb}, ${to} answered ${answer.model ?? "the request"}`
      : `${modelName(failed)} ${verb}, ${modelName(answer)} answered`,
    detail: sameModel
      ? `${from} returned ${failure}. ${to} was next in the plan.`
      : `${from} returned ${failure}, so ${typeof policy === "string" ? `the ${policy} policy` : "routing"} tried its next model.`,
    extra:
      routing?.extra !== null &&
      routing?.extra !== undefined &&
      routing.extra > 0
        ? routing.extra
        : undefined,
    firstChoice,
    requests,
    rates: rows.length ? rows : undefined,
    ratesNote: rows.length
      ? sameModel
        ? firstRates === null || firstCost === null
          ? undefined
          : `The ${firstChoice ?? from} figure estimates the same request at ${firstChoice ?? from}'s rates, keeping any tool charges fixed.`
        : 'Different models tokenize and answer differently, so there is no "would have cost" figure. Only the rates are compared.'
      : undefined,
  }
}

function firstChoiceOf(span: TraceSpan): string | null {
  const routing = spanRouting(span)
  const selector =
    routing?.firstChoice ??
    (typeof span.attributes["otari.routing.first_choice"] === "string"
      ? span.attributes["otari.routing.first_choice"]
      : null)
  return selector ? offeringProvider(selector) : null
}

const STAY: Record<
  Exclude<RoutingMove, "fallback">,
  {
    word: string
    detail: (to: string, from: string, isPricier: boolean) => string
  }
> = {
  pinned: {
    word: "Pinned",
    detail: (_to, from) =>
      `Routing keeps a session on the offering that last answered, so its prompt cache carries over. ${from} was not tried again.`,
  },
  routed: {
    word: "Routed",
    detail: (to, from, isPricier) =>
      `The ranker put ${to} ahead of ${from}${isPricier ? ", at a higher price" : ""}.`,
  },
}

// A run of requests a session pin, or the ranker, kept off the first choice is
// one event, so a long session does not list the same move request by request.
function stayEvents(
  calls: readonly TraceSpan[],
  requestWord: (span: TraceSpan | undefined) => string | undefined,
): GatewayEvent[] {
  const events: GatewayEvent[] = []
  let run: TraceSpan[] = []
  let move: Exclude<RoutingMove, "fallback"> | null = null
  const close = () => {
    if (!move || run.length === 0) return
    const [first] = run
    const last = run[run.length - 1]
    const to = providerOf(first) ?? modelName(first)
    const from = firstChoiceOf(first) ?? "The first choice"
    const extras = run
      .map((span) => spanRouting(span)?.extra)
      .filter((value): value is number => typeof value === "number")
    const extra = extras.reduce((total, value) => total + value, 0)
    const firstWord = requestWord(first)
    const lastWord = requestWord(last)
    const lastNumber = lastWord?.replace("request ", "")
    events.push({
      spanId: first.span_id,
      at: at(first),
      word: STAY[move].word,
      tone: "info",
      title:
        move === "pinned"
          ? `Stayed on ${to} for ${run.length === 1 ? "the next request" : `${run.length} requests`}`
          : `Routed to ${to} for ${run.length === 1 ? "one request" : `${run.length} requests`}`,
      detail: STAY[move].detail(to, from, extra > 0),
      extra: extra > 0 ? extra : undefined,
      firstChoice: firstChoiceOf(first),
      requests:
        run.length === 1 || !firstWord || !lastNumber
          ? firstWord
          : `requests ${firstWord.replace("request ", "")} to ${lastNumber}`,
    })
    run = []
    move = null
  }
  for (const span of calls) {
    if (span.outcome !== "ok") continue
    const routing = spanRouting(span)
    const next = routing && routing.move !== "fallback" ? routing.move : null
    if (
      next === null ||
      next !== move ||
      (run.length > 0 && run[0].provider !== span.provider)
    ) {
      close()
    }
    if (next !== null) {
      move = next
      run.push(span)
    }
  }
  close()
  return events
}
