// Shapes after Langfuse's trace and observation records (see
// LANGFUSE-LICENSE.md), filled from the trace API by `fromApi.ts`.

import type {
  TraceGateSummary,
  TraceSearchCharge,
  TraceSearchChargeLine,
  TraceSpan,
  TraceToolCost,
} from "@/client"

import type { ChipTone } from "@/design-system/indicators/Chip"

import type { ContextWeights, SessionRequests } from "./contextMap"
import type { Explanation, NoInput } from "./explain"
import type { FailureFacts } from "./failure"
import type { GatewayEvent, GuardrailVerdict } from "./gateway"
import type { ServedBy, SpanRouting } from "./routing"
import type { SessionStats } from "./sessionStats"
import type { ToolCostBreakdown } from "./toolCostBreakdown"

// GUARDRAIL and MCP are the gateway's own work, which Langfuse has no type for.
export type ObservationType =
  | "SPAN"
  | "GENERATION"
  | "AGENT"
  | "TOOL"
  | "GUARDRAIL"
  | "MCP"

export type ObservationLevel = "DEFAULT" | "WARNING" | "ERROR"

export type ObservationTiming =
  | { timing?: "measured"; startMs: number; endMs: number }
  | { timing: "unavailable"; startMs?: never; endMs?: never }

export type Observation = ObservationFields & ObservationTiming

interface ObservationFields {
  id: string
  parentObservationId: string | null
  type: ObservationType
  name: string
  /** Provider execution and response order, independent of timing. */
  executor?: string
  ordinal?: number
  level: ObservationLevel
  /** A tool call that returned an error to the agent, which read it like any other result. */
  returnedError?: boolean
  statusMessage?: string
  turnNumber?: number
  /** A gateway call that failed or was cut: what Otari recorded of why. */
  failure?: FailureFacts
  /** Names the failure in the tree and the timeline, in place of the level's chip. */
  chip?: { label: string; tone: ChipTone }
  // GENERATION only, the fields a gateway request carries.
  model?: string
  provider?: string
  /** The whole prompt, cached tokens included. */
  promptTokens?: number
  completionTokens?: number
  cachedTokens?: number
  cacheWriteTokens?: number
  reasoningTokens?: number
  /** The model's context window, where the catalog knows it. */
  contextWindow?: number
  /** Characters per kind of input, for a request the gateway served. */
  context?: ContextWeights
  cost?: number
  /** A gateway LLM call's request group: every attempt the request made. */
  requestGroupId?: string
  /** A gateway request served inside an attested enclave, encrypted for it by the client. */
  isPrivate?: boolean
  /** How a served model request left its plan's first choice, where that cost more or cannot be compared. */
  routing?: SpanRouting
  /** A request whose served call fell back, marked on the request's own row. */
  fellBack?: boolean
  /** Why a recovered attempt failed, in a word or two ("HTTP 503"). */
  recoveredLabel?: string
  /** A served request with no price on file, which reads "no price", never as free. */
  noPrice?: boolean
  input?: unknown
  output?: unknown
  /** Why there is no input, for a span or turn that has none. */
  noInput?: NoInput
  metadata?: Record<string, string>
  /** A guardrail gate's check: what the gate is, what it decided and what it read. */
  gate?: GateCheck
  /** What the span means, in a sentence and a few facts. */
  explain?: Explanation
  /** Carries what the rows under it cost (a turn), so a total does not count it again. */
  isRollup?: boolean
  /** A tool call's estimated cost, read off the model requests either side of it. */
  estimate?: TraceToolCost
  /** What settlement charged for this one search, at its line's per-search rate. Never part of a total. */
  searchCharge?: TraceSearchCharge
  /** A model request's web search charge lines, as its usage row settled them. */
  searchChargeLines?: TraceSearchChargeLine[]
  /** A detail of the row above it (a permission decision, a run, a group of gates), not work of its own. */
  detail?: boolean
}

export interface GateCheck {
  gateId: string
  verdict: GuardrailVerdict
  message: string | null
  gateType: string | null
  enforcement: "required" | "advisory" | null
  runs: string[]
  origin: "repo" | "user" | null
  /** The moment this check ran at, which may be one of several in `runs`. */
  moment: string | null
  digest: string | null
  evidence: string | null
  detail: string | null
  /** What a judge gate's model calls ran on and used; null for a gate that called no model. */
  judge: JudgeCalls | null
}

export interface JudgeCalls {
  model: string
  /** The whole prompt, cached tokens included. */
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  /** Null until the usage ledger has priced them. */
  cost: number | null
}

export interface Trace {
  workspaceId?: string
  id: string
  name: string
  /** The agent that ran it, where the gateway recognized one. */
  harness?: string | null
  /** The language the client was written in, where its headers said. */
  clientLanguage?: string | null
  /** The client's version, from its own `User-Agent`; never an SDK's package-version header. */
  clientVersion?: string | null
  timestamp: string
  observations: Observation[]
  /** The list row's own totals, which the panel shows until the spans arrive. */
  listed?: {
    latencyMs: number
    cost: number
    promptTokens: number
    completionTokens: number
  }
  /** Absent until the session's spans have loaded. */
  gateway?: {
    events: GatewayEvent[]
    /** Each gate a coding agent's hook reported, the ones that did something first. */
    gates: TraceGateSummary[]
    /** Empty when the session's requests named no key. */
    apiKeyId: string
    cost: number
    /** Priced by Otari from what the agent reported, at the deployment's API rates, not billed through it. */
    isAtApiPrices: boolean
    /** What each tool cost, estimated; null when no call could be. */
    toolCosts: ToolCostBreakdown | null
    stats: SessionStats
    /** Who answered the session's requests, against the first choice; null with no answered request. */
    servedBy: ServedBy | null
    /** Its last model request with any input, and its fullest, which the context map is read from. */
    context?: SessionRequests
    /** Model-request spans as returned by trace detail, before presentation tree expansion. */
    modelSpans: TraceSpan[]
    /** True when trace detail contains only part of the session's spans. */
    truncated: boolean
  }
}

export interface TraceTotals {
  latencyMs: number
  promptTokens: number
  completionTokens: number
  cachedTokens: number
  cacheWriteTokens: number
  totalTokens: number
  totalCost: number
  models: string[]
}

export function summarizeTrace(trace: Trace): TraceTotals {
  let latencyMs = 0
  let promptTokens = 0
  let completionTokens = 0
  let cachedTokens = 0
  let cacheWriteTokens = 0
  let totalCost = 0
  const models = new Set<string>()
  for (const o of trace.observations) {
    if (o.timing !== "unavailable") latencyMs = Math.max(latencyMs, o.endMs)
    // A turn repeats its generations' tokens as its own, so only generations count.
    if (o.type === "GENERATION") {
      promptTokens += o.promptTokens ?? 0
      completionTokens += o.completionTokens ?? 0
      cachedTokens += o.cachedTokens ?? 0
      cacheWriteTokens += o.cacheWriteTokens ?? 0
      // Only a request's model: a judge gate names the model it called too.
      if (o.model) models.add(o.model)
    }
    if (!o.isRollup) totalCost += o.cost ?? 0
  }
  return {
    latencyMs,
    promptTokens,
    completionTokens,
    cachedTokens,
    cacheWriteTokens,
    totalTokens: promptTokens + completionTokens,
    totalCost,
    models: [...models],
  }
}
