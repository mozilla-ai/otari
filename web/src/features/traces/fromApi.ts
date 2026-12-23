import type {
  TraceDetail,
  TraceGateSummary,
  TraceSpan,
  TraceSummary,
  TraceTurn,
} from "@/client"
import { contextWeightsOf, sessionRequests } from "./contextMap"
import {
  explainSpan,
  GATES_NO_INPUT,
  type GateTally,
  gateGroupExplanation,
  groupWords,
  noInput,
  PRIVATE_NO_INPUT,
  TURN_NO_INPUT,
} from "./explain"
import {
  failureChip,
  failureFactsOf,
  failureLabel,
  type GuardrailVerdict,
  gateVerdict,
  gatewayEvents,
  guardrailProfile,
  guardrailVerdict,
  laterCalls,
  mcpServer,
} from "./gateway"
import { buildPromptCache } from "./promptCache"
import { gatewayOutcome, servedBy, spanRouting } from "./routing"
import { inSubagentOf, sessionStats } from "./sessionStats"
import { toolCostBreakdown } from "./toolCostBreakdown"
import {
  buildTraceTree,
  type SpanNode,
  sessionDurationMs,
  sessionName,
  spanLabel,
} from "./traceModel"
import type {
  GateCheck,
  Observation,
  ObservationLevel,
  ObservationTiming,
  ObservationType,
  Trace,
} from "./types"

const TYPE_BY_KIND: Record<string, ObservationType> = {
  llm: "GENERATION",
  tool: "TOOL",
  agent: "AGENT",
  guardrail: "GUARDRAIL",
  mcp_connect: "MCP",
}

const TURN_LEVEL: Record<TraceTurn["state"], ObservationLevel> = {
  active: "DEFAULT",
  completed: "DEFAULT",
  failed: "ERROR",
  incomplete: "WARNING",
}

const GUARDRAIL_LEVEL: Record<GuardrailVerdict, ObservationLevel> = {
  passed: "DEFAULT",
  blocked: "ERROR",
  flagged: "WARNING",
  refused: "ERROR",
  unchecked: "WARNING",
}

const GUARDRAIL_STATUS: Record<GuardrailVerdict, string | undefined> = {
  passed: undefined,
  blocked: "Flagged, and the request was refused.",
  flagged: "Flagged in monitor mode. The request still went to the model.",
  refused: "Could not run, and the request was refused.",
  unchecked: "Could not run. The request went to the model unchecked.",
}

// A gate that fired is the guardrail working, so it asks for attention, not alarm.
// Only one that could not decide is a failure.
const GATE_LEVEL: Record<GuardrailVerdict, ObservationLevel> = {
  passed: "DEFAULT",
  blocked: "WARNING",
  flagged: "WARNING",
  refused: "ERROR",
  unchecked: "ERROR",
}

const GATE_STATUS: Record<GuardrailVerdict, string | undefined> = {
  passed: undefined,
  blocked: "Blocked the agent's action.",
  flagged: "Flagged. The gate is advisory, so the agent went ahead.",
  refused: "Could not decide, and blocked the agent's action.",
  unchecked: "Could not decide. The action went ahead unchecked.",
}

const REFUSED_BY: Record<string, string> = {
  hook: "Blocked by a hook before it ran.",
  user: "Refused by the user.",
  config: "Refused by a permission rule.",
}

function spanLevel(
  span: TraceSpan,
  verdict: GuardrailVerdict | null,
  siblings: readonly TraceSpan[],
): ObservationLevel {
  if (verdict) {
    return gateVerdict(span) ? GATE_LEVEL[verdict] : GUARDRAIL_LEVEL[verdict]
  }
  if (span.outcome === "blocked") return "WARNING"
  if (span.outcome !== "error") return "DEFAULT"
  if (!span.recovered) return "ERROR"
  const { answer, terminalOutcome } = laterCalls(span, siblings)
  return terminalOutcome === "error" && !answer ? "ERROR" : "WARNING"
}

function returnedError(span: TraceSpan): boolean {
  return (
    span.kind === "tool" && span.attributes["otari.tool.succeeded"] === false
  )
}

function spanStatus(
  span: TraceSpan,
  verdict: GuardrailVerdict | null,
  gateMessages: ReadonlyMap<string, string>,
  blockedBy: readonly string[] = [],
  siblings: readonly TraceSpan[],
): string | undefined {
  if (verdict && gateVerdict(span)) {
    const said = GATE_STATUS[verdict]
    const gateId = span.attributes["otari.gate.id"]
    const message =
      typeof gateId === "string" ? gateMessages.get(gateId) : undefined
    // A passing gate's message describes a failure it did not find.
    return said && message ? `${said} ${message}` : said
  }
  if (verdict) return GUARDRAIL_STATUS[verdict]
  if (span.outcome === "blocked" && blockedBy.length > 0) {
    const said = blockedBy
      .map((gateId) => gateMessages.get(gateId))
      .filter((message) => message !== undefined)
    return [`Blocked by ${blockedBy.join(", ")} before it ran.`, ...said].join(
      " ",
    )
  }
  if (span.outcome === "blocked") {
    const source = span.attributes["otari.tool.decision_source"]
    return (
      (typeof source === "string" &&
        REFUSED_BY[source.startsWith("user_") ? "user" : source]) ||
      "Blocked before it ran."
    )
  }
  if (returnedError(span)) {
    return "Returned an error, which the agent read like any other result. A command returns one when it exits with a non-zero status, as grep finding nothing or a failing test does, so it is not counted as an error of the session."
  }
  if (span.outcome !== "error") return undefined
  if (span.kind === "mcp_connect") {
    return "Connecting to the server or listing its tools failed."
  }
  const error = failureLabel(span.error_class)
  if (!span.recovered) return error
  const { answer, terminalOutcome } = laterCalls(span, siblings)
  if (answer) {
    const outcome = gatewayOutcome(siblings, span.request_id)
    if (outcome === "ok") return `${error}, recovered by a fallback`
    if (outcome === "unknown")
      return `${error}, fallback answered, gateway completion unknown`
    if (outcome === "cancelled")
      return `${error}, fallback answered, client disconnected`
    return `${error}, fallback answered, gateway request failed`
  }
  if (terminalOutcome === "cancelled")
    return `${error}, the client disconnected during the retry`
  return terminalOutcome === "error"
    ? `${error}, the fallback also failed`
    : `${error}, routing tried the next candidate`
}

// What the span was about, where the deployment keeps content: the one value on
// its own, so a command or a prompt reads as text rather than as an object.
function spanInput(span: TraceSpan): unknown {
  const { "tool.output": _output, ...input } = span.content
  const values = Object.values(input)
  if (values.length === 0) return undefined
  return values.length === 1 ? values[0] : input
}

// What a tool returned, where the deployment and the workspace keep tool output.
function spanOutput(span: TraceSpan): string | undefined {
  if (span.content_private) return undefined
  return span.content["tool.output"]
}

function stringAttribute(span: TraceSpan, key: string): string | null {
  const value = span.attributes[key]
  return typeof value === "string" ? value : null
}

function gateOrigin(value: string | null): GateCheck["origin"] {
  return value === "repo" || value === "user" ? value : null
}

// A gate's check, joined to what the session's guardrail says about the gate.
// What the check read travels on one of its gate spans, found by the OTLP trace
// every gate of one check shares.
function gateCheck(
  span: TraceSpan,
  gates: ReadonlyMap<string, TraceGateSummary>,
  checkEvidence: ReadonlyMap<string, string>,
): GateCheck | undefined {
  const verdict = gateVerdict(span)
  const gateId = stringAttribute(span, "otari.gate.id")
  if (!verdict || !gateId) return undefined
  const declared = gates.get(gateId)
  return {
    gateId,
    verdict,
    message: declared?.message ?? null,
    gateType: declared?.gate_type ?? stringAttribute(span, "otari.gate.type"),
    enforcement: declared?.enforcement ?? null,
    runs: declared?.runs ?? [],
    origin:
      declared?.origin ??
      gateOrigin(stringAttribute(span, "otari.gate.origin")),
    moment: span.operation,
    digest: stringAttribute(span, "otari.policy.digest"),
    evidence:
      span.content["gate.evidence"] ??
      (span.otel_trace_id ? checkEvidence.get(span.otel_trace_id) : null) ??
      null,
    detail: span.content["gate.detail"] ?? null,
    judge: span.model
      ? {
          model: span.model,
          inputTokens: span.input_tokens ?? 0,
          outputTokens: span.output_tokens ?? 0,
          cacheReadTokens: span.cache_read_tokens ?? 0,
          cacheWriteTokens: span.cache_write_tokens ?? 0,
          cost: span.cost ?? null,
        }
      : null,
  }
}

function spanMetadata(span: TraceSpan): Record<string, string> {
  const metadata: Record<string, string> = { Kind: span.kind }
  if (span.operation) metadata.Operation = span.operation
  metadata.Origin = span.origin
  if (span.tool_type) metadata["Tool type"] = span.tool_type
  if (span.tool_call_id) metadata["Tool call ID"] = span.tool_call_id
  if (span.kind === "guardrail") {
    metadata.Profile = guardrailProfile(span) ?? "Unknown"
  }
  if (span.kind === "mcp_connect") {
    metadata.Server = mcpServer(span) ?? "Unknown"
  }
  if (span.request_id) metadata["Request ID"] = span.request_id
  // A client-run tool's start is inferred from the step before it.
  if (span.approximate) metadata.Timing = "Approximate"
  for (const [key, value] of Object.entries(span.attributes)) {
    metadata[key] = String(value)
  }
  return metadata
}

// A session as the explorer draws it. Without `detail` it is the list row alone,
// so the peek can open on the summary while the spans load. Turns become parent
// observations over their steps once a session has more than one, the grouping
// `buildTraceTree` reads from the API; a single request is not wrapped in one.
export function toTrace(summary: TraceSummary, detail?: TraceDetail): Trace {
  const origin = Date.parse(summary.started_at)
  const offset = (iso: string | null) =>
    iso == null ? null : Math.max(0, Date.parse(iso) - origin)
  const observations: Observation[] = []

  if (detail) {
    const tree = buildTraceTree(detail)
    const turnOf = new Map<string, string>()
    if (tree.turns.length > 1) {
      for (const { turn, steps } of tree.turns) {
        const id = `turn-${turn.index}`
        for (const step of steps) turnOf.set(step.span.span_id, id)
        const starts = steps.map((s) => offset(s.span.start_time) ?? 0)
        const startMs =
          offset(turn.started_at) ?? (starts.length ? Math.min(...starts) : 0)
        const endMs = offset(turn.ended_at) ?? startMs
        observations.push({
          id,
          parentObservationId: null,
          type: "SPAN",
          name: turn.continued ? "Earlier steps" : `Turn ${turn.index + 1}`,
          startMs,
          endMs: Math.max(startMs, endMs),
          level: TURN_LEVEL[turn.state],
          statusMessage:
            turn.state === "failed" || turn.state === "incomplete"
              ? `Turn ${turn.state}`
              : undefined,
          promptTokens: turn.input_tokens,
          completionTokens: turn.output_tokens,
          cachedTokens: turn.cache_read_tokens,
          cost: turn.cost > 0 ? turn.cost : undefined,
          noInput: TURN_NO_INPUT,
          isRollup: true,
          turnNumber: turn.index + 1,
          metadata: {
            State: turn.state,
            "Model requests": String(turn.llm_calls),
            "Tool calls": String(turn.tool_calls),
          },
        })
      }
    }

    const byId = new Map(detail.spans.map((span) => [span.span_id, span]))
    const estimates = new Map(
      detail.tool_costs.map((cost) => [cost.span_id, cost]),
    )
    // The gates that stopped each tool call, by the tool call they hang under.
    const blockedBy = new Map<string, string[]>()
    for (const span of detail.spans) {
      const gateId = span.attributes["otari.gate.id"]
      const verdict = gateVerdict(span)
      if (
        (verdict === "blocked" || verdict === "refused") &&
        span.parent_span_id &&
        typeof gateId === "string"
      ) {
        blockedBy.set(span.parent_span_id, [
          ...(blockedBy.get(span.parent_span_id) ?? []),
          gateId,
        ])
      }
    }
    const gateSummaries = new Map(
      detail.gates.map((gate) => [gate.gate_id, gate] as const),
    )
    const checkEvidence = new Map(
      detail.spans.flatMap((span) => {
        const evidence = span.content["gate.evidence"]
        return evidence && span.otel_trace_id
          ? [[span.otel_trace_id, evidence] as const]
          : []
      }),
    )
    const gateMessages = new Map(
      detail.gates.flatMap((gate) =>
        gate.message ? [[gate.gate_id, gate.message] as const] : [],
      ),
    )
    const isGate = (node: SpanNode) =>
      node.span.kind === "guardrail" &&
      typeof node.span.attributes["otari.gate.id"] === "string"
    const tallyOf = (nodes: SpanNode[]): GateTally => {
      const tally: GateTally = {}
      for (const { span } of nodes) {
        const verdict = gateVerdict(span)
        if (verdict) tally[verdict] = (tally[verdict] ?? 0) + 1
      }
      return tally
    }
    const parentOf = (span: TraceSpan) =>
      span.parent_span_id && byId.has(span.parent_span_id)
        ? span.parent_span_id
        : (turnOf.get(span.span_id) ?? null)
    // A gateway request that made one LLM call and nothing else is that call,
    // so the call takes the request's row rather than sitting alone under it.
    // A request with a fallback, a gateway-run tool, a gate, or content or an
    // error of its own keeps its row, so nothing it carries is lost.
    const loneCall = ({ span, children }: SpanNode) => {
      const [call] = children
      return span.kind === "step" &&
        span.operation !== "interaction" &&
        Object.keys(span.content).length === 0 &&
        !span.content_private &&
        (span.error_class === null || span.outcome !== "ok") &&
        children.length === 1 &&
        call.span.kind === "llm" &&
        call.children.length === 0 &&
        call.span.outcome === span.outcome
        ? call
        : undefined
    }
    // A request that fell back is marked on its own row, and reads "no price"
    // there when the call that answered has none.
    const fellBack = new Set<TraceSpan>()
    const unpriced = new Set<TraceSpan>()
    const movedRequests = new Map<string, TraceSpan>()
    for (const span of detail.spans) {
      const routing = span.kind === "llm" ? spanRouting(span) : null
      if (
        span.origin === "gateway" &&
        span.kind === "llm" &&
        span.outcome === "ok" &&
        span.cost == null
      )
        unpriced.add(span)
      if (!routing) continue
      if (routing.move === "fallback" && span.request_id) {
        movedRequests.set(span.request_id, span)
      }
    }
    for (const span of detail.spans) {
      const served =
        span.kind === "step" && span.request_id
          ? movedRequests.get(span.request_id)
          : undefined
      if (!served) continue
      fellBack.add(span)
      if (served.cost == null) unpriced.add(span)
    }
    const adoptedBy = new Map<string, string | null>()
    // The request whose row a lone call took, so the row says why that request shows nothing.
    const foldedInto = new Map<string, TraceSpan>()
    // A span's gates go under one row of their own, so a tool call reads as one
    // line until it is opened, and its gates as one more until they are.
    const visit = (node: SpanNode, parentOverride?: string) => {
      const { span } = node
      const call = loneCall(node)
      if (call) {
        adoptedBy.set(call.span.span_id, parentOf(span))
        foldedInto.set(call.span.span_id, span)
        visit(call)
        return
      }
      const adopter = adoptedBy.get(span.span_id)
      const gateNodes = node.children.filter(isGate)
      const tally = gateNodes.length ? tallyOf(gateNodes) : undefined
      const verdict =
        span.kind === "guardrail"
          ? guardrailVerdict(
              span,
              span.parent_span_id ? byId.get(span.parent_span_id) : undefined,
            )
          : null
      const startMs = offset(span.start_time ?? span.end_time)
      const timing: ObservationTiming =
        startMs === null
          ? { timing: "unavailable" }
          : {
              timing: "measured",
              startMs,
              endMs: Math.max(
                startMs,
                offset(span.end_time) ?? startMs + (span.duration_ms ?? 0),
              ),
            }
      const input = spanInput(span)
      const gate = gateCheck(span, gateSummaries, checkEvidence)
      const folded = foldedInto.get(span.span_id)
      const failure = failureFactsOf(span, detail.spans)
      observations.push({
        failure,
        chip: failure ? failureChip(failure) : undefined,
        id: span.span_id,
        parentObservationId:
          parentOverride ?? (adopter === undefined ? parentOf(span) : adopter),
        explain: explainSpan(
          span,
          span.parent_span_id ? byId.get(span.parent_span_id) : undefined,
          blockedBy.get(span.span_id) ?? [],
          tally,
          summary.api_key_id ?? null,
          summary.workspace_id,
        ),
        type: TYPE_BY_KIND[span.kind] ?? "SPAN",
        name: spanLabel(span),
        input,
        output: spanOutput(span),
        // A gate can read its evidence off a sibling gate of the same check.
        noInput: span.content_private
          ? PRIVATE_NO_INPUT
          : input === undefined && !gate?.evidence
            ? noInput(folded?.opens_turn ? folded : span)
            : undefined,
        gate,
        detail:
          span.operation === "tool.blocked_on_user" ||
          span.operation === "tool.execution" ||
          parentOverride !== undefined,
        ...timing,
        executor:
          typeof span.attributes["otari.tool.executor"] === "string"
            ? span.attributes["otari.tool.executor"]
            : undefined,
        ordinal:
          typeof span.attributes["otari.tool.ordinal"] === "number"
            ? span.attributes["otari.tool.ordinal"]
            : undefined,
        level: spanLevel(span, verdict, detail.spans),
        returnedError: returnedError(span),
        statusMessage: spanStatus(
          span,
          verdict,
          gateMessages,
          blockedBy.get(span.span_id),
          detail.spans,
        ),
        model: span.model ?? undefined,
        provider: span.provider ?? undefined,
        promptTokens: span.input_tokens ?? undefined,
        completionTokens: span.output_tokens ?? undefined,
        cachedTokens: span.cache_read_tokens ?? undefined,
        cacheWriteTokens: span.cache_write_tokens ?? undefined,
        reasoningTokens: span.reasoning_tokens ?? undefined,
        contextWindow: span.context_window ?? undefined,
        context: contextWeightsOf(span.attributes),
        isPrivate:
          span.attributes["otari.private_inference"] === true || undefined,
        routing: spanRouting(span) ?? undefined,
        fellBack: fellBack.has(span) || undefined,
        recoveredLabel:
          span.kind === "llm" && span.outcome === "error" && span.recovered
            ? failureLabel(span.error_class)
            : undefined,
        noPrice: unpriced.has(span) || undefined,
        cost: span.cost ?? undefined,
        requestGroupId:
          span.kind === "llm" && span.origin === "gateway"
            ? (span.request_id ?? undefined)
            : undefined,
        estimate: estimates.get(span.span_id),
        searchCharge: span.search_charge ?? undefined,
        searchChargeLines: span.search_charge_lines?.length
          ? span.search_charge_lines
          : undefined,
        metadata: spanMetadata(span),
      })
      for (const child of node.children) if (!isGate(child)) visit(child)
      if (tally) {
        const groupId = `${span.span_id}:gates`
        const starts = gateNodes.map(
          (gate) => offset(gate.span.start_time ?? gate.span.end_time) ?? 0,
        )
        const ends = gateNodes.map(
          (gate) => offset(gate.span.end_time) ?? startMs ?? 0,
        )
        observations.push({
          id: groupId,
          parentObservationId: span.span_id,
          type: "GUARDRAIL",
          detail: true,
          name: `Gates · ${groupWords(tally, gateNodes.length)}`,
          startMs: Math.min(...starts),
          endMs: Math.max(...starts, ...ends),
          level:
            tally.refused || tally.unchecked
              ? "ERROR"
              : tally.blocked || tally.flagged
                ? "WARNING"
                : "DEFAULT",
          explain: gateGroupExplanation(
            tally,
            span.kind === "step",
            gateNodes.length,
          ),
          noInput: GATES_NO_INPUT,
        })
        for (const gate of gateNodes) visit(gate, groupId)
      }
    }
    for (const { steps } of tree.turns) for (const step of steps) visit(step)
    for (const root of tree.roots) visit(root)

    // A turn costs what everything under it cost. The API's own figure counts
    // only the requests directly under the turn's steps, which leaves out a
    // subagent's requests and a judge gate's, so the turn's row would say
    // less than the rows under it add up to.
    const rows = new Map(observations.map((o) => [o.id, o]))
    const costUnder = new Map<string, number>()
    for (const o of observations) {
      if (o.isRollup || !o.cost) continue
      let above = rows.get(o.parentObservationId ?? "")
      while (above) {
        if (above.isRollup) {
          costUnder.set(above.id, (costUnder.get(above.id) ?? 0) + o.cost)
        }
        above = rows.get(above.parentObservationId ?? "")
      }
    }
    for (const o of observations) {
      if (o.isRollup) o.cost = costUnder.get(o.id)
    }
    // A turn names the worst of what failed under it: a failure nothing
    // recovered, then a disconnect, then a fallback that answered.
    const turnChips = new Map<string, NonNullable<Observation["chip"]>>()
    const rank = (chip: NonNullable<Observation["chip"]>) =>
      chip.tone === "danger" ? 3 : chip.tone === "neutral" ? 2 : 1
    for (const o of observations) {
      if (!o.failure || !o.chip) continue
      if (tree.turns.length === 1) o.turnNumber = tree.turns[0].turn.index + 1
      const chip =
        o.failure.answer && !o.failure.gatewayOutcome
          ? { label: "Fell back", tone: "warning" as const }
          : o.chip
      let above = rows.get(o.parentObservationId ?? "")
      while (above) {
        if (above.isRollup) {
          o.turnNumber = above.turnNumber
          const held = turnChips.get(above.id)
          if (!held || rank(chip) > rank(held)) turnChips.set(above.id, chip)
        }
        above = rows.get(above.parentObservationId ?? "")
      }
    }
    for (const [id, chip] of turnChips) {
      const turn = rows.get(id)
      if (turn && (turn.level !== "ERROR" || chip.tone === "danger"))
        turn.chip = chip
    }
  }

  return {
    id: summary.trace_id,
    workspaceId: summary.workspace_id,
    name: sessionName(summary),
    harness: summary.harness,
    clientLanguage: summary.client_language,
    clientVersion: summary.client_version,
    timestamp: summary.started_at,
    observations,
    listed: detail
      ? undefined
      : {
          latencyMs: sessionDurationMs(summary),
          cost: summary.cost,
          promptTokens: summary.input_tokens,
          completionTokens: summary.output_tokens,
        },
    gateway: detail
      ? {
          events: gatewayEvents(detail),
          gates: detail.gates,
          apiKeyId: summary.api_key_id ?? "",
          cost: summary.cost,
          isAtApiPrices: detail.spans.some(
            (span) =>
              span.kind === "llm" &&
              span.origin === "otlp" &&
              span.cost != null,
          ),
          toolCosts: toolCostBreakdown(detail, summary.cost),
          stats: sessionStats(summary, detail),
          servedBy: servedBy(detail),
          context: sessionRequests(observations, inSubagentOf(detail.spans)),
          promptCache: buildPromptCache(detail.spans, {
            truncated: detail.truncated,
          }),
        }
      : undefined,
  }
}
