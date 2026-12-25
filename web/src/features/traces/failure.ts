import type { ChipTone } from "@/design-system/indicators/Chip"
import { formatMoney } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"

import { lookUpError } from "./errorCatalog"

// What a failed gateway call means, worded from what Otari recorded of it: the
// status, the `Otari-Error-Code` and its reason, and whether a later candidate
// answered. Billing, plans, credentials, recovery and disconnects keep these
// exact sentences. A failure that came from the provider is also looked up in
// the reviewed error catalog, whose entry, when one matches, gives the next step.

export interface FailureFacts {
  statusCode: number | null
  errorCode: string | null
  errorReason: string | null
  provider: string | null
  model?: string | null
  /** The client ended the stream: nothing failed. */
  isCancelled: boolean
  gatewayOutcome?: "unknown" | "error" | "blocked" | "cancelled"
  retryOutcome?: "unknown" | "cancelled"
  /** Another candidate of the same request answered, and what that cost. */
  answer?: { provider: string | null; cost: number | null }
  /** What this attempt cost, where the usage row was read. */
  cost?: number | null
}

export type FailureKind =
  | "out_of_funds"
  | "plan_used_up"
  | "plan_unpaid"
  | "payment_required"
  | "pricing_required"
  | "forbidden"
  | "rate_limited"
  | "otari_rate_limited"
  | "disconnected"
  | "provider_account"
  | "credential"
  | "context_too_long"
  | "budget"
  | "rejected"
  | "provider_error"
  | "not_sent"
  | "unknown"

export type FailureAction = { label: string; to: "billing" | "routing" }

export interface Failure {
  kind: FailureKind
  /** The header's class: "Out of funds", "Rejected by Bedrock". */
  title: string
  /** The chip's class, short enough for a timeline lane. */
  short: string
  tone: ChipTone
  /** Who decided: "Refused by Otari, not the provider", "Fireworks answered the request". */
  origin: string
  /** "402 · insufficient_funds · wallet_empty", or what is missing of it. */
  code: string
  /** Otari's own sentence. */
  copy: string
  /** What the attempt cost, and whether another answered. */
  charge: string | null
  /** The one thing to do, where Otari's own sentence does not already say it. */
  next: string | null
  /** A later candidate answered, so the next step is about the next time. */
  isRecovered: boolean
  action: FailureAction | null
  /** The provider whose text the disclosure shows. */
  source: string
  /** Otari refused it, so the message is Otari's own, the one the agent received. */
  isOtariRefusal: boolean
  /** Shown open: there is no sentence of Otari's that says more. */
  isMessageOpen: boolean
  /** Came from the provider, so the error catalog may say more. */
  isCatalogued: boolean
}

const RATE_LIMIT_CODES = new Set(["upstream_rate_limited"])
const CONTEXT_CODES = new Set(["context_length_exceeded", "request_too_large"])
const BUDGET_CODES = new Set([
  "budget_exceeded",
  "end_user_limit_reached",
  "key_limit_needs_approval",
])

// Astra's lines, verbatim.
const OUT_OF_FUNDS_COPY =
  "Your organization had insufficient funds for this request. Add funds in Billing, then try again."
const DISCONNECTED_COPY =
  "The client disconnected before the response finished."
const PROVIDER_ACCOUNT_COPY =
  "Otari's provider account is unavailable. Try another provider or contact Otari support."
const UNKNOWN_COPY =
  "The request failed, but Otari didn't receive enough information to determine why."

const NOT_CHARGED = "Nothing was charged. Your agent received the same message."
const RECOVERED = "Already recovered, no retry needed."

export function providerName(provider: string | null | undefined): string {
  return provider ? providerDisplayName(provider) : "the provider"
}

function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** The status a span's `error_class` carries, as `status_429`. */
export function statusOf(errorClass: string | null): number | null {
  const found = errorClass ? /^status_(\d{3})$/.exec(errorClass) : null
  return found ? Number(found[1]) : null
}

function codeLine(facts: FailureFacts): string {
  const parts = [
    facts.statusCode === null ? null : String(facts.statusCode),
    facts.errorCode,
    facts.errorReason,
  ].filter((part) => part !== null)
  if (parts.length === 0) return "No status or code recorded"
  if (!facts.errorCode && facts.statusCode !== null && facts.statusCode < 500)
    parts.push("no code recorded")
  return parts.join(" · ")
}

function answered(
  facts: FailureFacts,
  what: string,
): { origin: string; copy: string; charge: string } | null {
  if (!facts.answer) return null
  const by = capitalized(providerName(facts.answer.provider))
  const cost =
    facts.answer.cost === null ? "" : ` for ${formatMoney(facts.answer.cost)}`
  return {
    origin: `${by} answered the request`,
    copy: `${capitalized(providerName(facts.provider))} ${what} this attempt${what === "rejected" && facts.statusCode !== null ? ` with HTTP ${facts.statusCode}` : ""}. ${by} answered instead${cost}.`,
    charge:
      facts.cost == null
        ? RECOVERED
        : facts.cost === 0
          ? `${RECOVERED} This attempt was not charged.`
          : `${RECOVERED} This attempt cost ${formatMoney(facts.cost)}.`,
  }
}

export function classifyFailure(
  facts: FailureFacts,
  hasMessage: boolean,
): Failure {
  const failure = classify(facts, hasMessage)
  if (facts.answer && facts.gatewayOutcome) {
    const unknown = facts.gatewayOutcome === "unknown"
    const cancelled = facts.gatewayOutcome === "cancelled"
    const by = capitalized(providerName(facts.answer.provider))
    const result = unknown
      ? "the trace does not show whether Otari completed the request"
      : cancelled
        ? "the client disconnected before the response finished"
        : "Otari recorded a failed request"
    return {
      ...failure,
      title: unknown
        ? "Gateway completion unknown"
        : cancelled
          ? "Client disconnected"
          : "Gateway request failed",
      short: "Fallback",
      tone: "warning",
      origin: failure.source,
      copy: `${by} answered the fallback attempt, but ${result}.`,
      next: "Check the client and gateway logs before retrying.",
      charge: null,
      action: null,
      isRecovered: false,
      isCatalogued: false,
    }
  }
  if (facts.retryOutcome)
    return {
      ...failure,
      short: "Retry",
      title:
        facts.retryOutcome === "cancelled"
          ? "Retry cancelled"
          : "Retry outcome unknown",
      tone: "warning",
      origin: failure.source,
      copy:
        facts.retryOutcome === "cancelled"
          ? "This attempt failed. The client disconnected while Otari tried another candidate."
          : "This attempt failed. Routing tried another candidate, but the trace does not show how the request ended.",
      next: null,
      charge: null,
      action: null,
      isCatalogued: false,
    }
  if (!facts.answer) return failure
  if (failure.isCatalogued) return { ...failure, tone: "warning" }
  const recovery = answered(facts, "failed on")
  if (!recovery) return failure
  const by = capitalized(providerName(facts.answer.provider))
  const cost =
    facts.answer.cost == null ? "" : ` for ${formatMoney(facts.answer.cost)}`
  return {
    ...failure,
    tone: "warning",
    origin: recovery.origin,
    charge: recovery.charge,
    copy: `${failure.copy} ${by} answered instead${cost}.`,
  }
}

function classify(facts: FailureFacts, hasMessage: boolean): Failure {
  const provider = providerName(facts.provider)
  const Provider = capitalized(provider)
  const code = codeLine(facts)
  const base = {
    code,
    source: Provider,
    isOtariRefusal: false,
    charge: null,
    next: null,
    isRecovered: !!facts.answer,
    action: null,
    isMessageOpen: false,
    isCatalogued: false,
  }
  const fromProvider = `From ${provider}`
  const status = facts.statusCode

  if (facts.isCancelled) {
    return {
      ...base,
      kind: "disconnected",
      title: "Disconnected",
      short: "Disconnected",
      tone: "neutral",
      origin: "Ended by the client",
      code: "Client disconnected",
      copy: DISCONNECTED_COPY,
    }
  }
  if (facts.errorCode === "insufficient_funds") {
    if (facts.errorReason === "plan_stopped") {
      return {
        ...base,
        kind: "plan_used_up",
        isOtariRefusal: true,
        title: "Plan used up",
        short: "Plan used up",
        tone: "danger",
        origin: "Refused by Otari, not the provider",
        copy: "Your plan's usage for this period is used up, and pay as you go is off. Turn on pay as you go in Billing, or wait for the plan to renew.",
        charge: NOT_CHARGED,
        action: { label: "Open Billing", to: "billing" },
      }
    }
    if (facts.errorReason === "plan_unpaid") {
      return {
        ...base,
        kind: "plan_unpaid",
        isOtariRefusal: true,
        title: "Plan unpaid",
        short: "Plan unpaid",
        tone: "danger",
        origin: "Refused by Otari, not the provider",
        copy: "Your plan's renewal is unpaid, and pay as you go is off. Update your card or turn on pay as you go in Billing.",
        charge: NOT_CHARGED,
        action: { label: "Open Billing", to: "billing" },
      }
    }
    return {
      ...base,
      kind: "out_of_funds",
      isOtariRefusal: true,
      title: "Out of funds",
      short: "Out of funds",
      tone: "danger",
      origin: "Refused by Otari, not the provider",
      copy: OUT_OF_FUNDS_COPY,
      charge: NOT_CHARGED,
      action: { label: "Add funds", to: "billing" },
    }
  }
  if (facts.errorCode === "pricing_required" || status === 402) {
    const missing = facts.errorCode === "pricing_required"
    const title = missing ? "Model price missing" : "Payment required"
    return {
      ...base,
      kind: missing ? "pricing_required" : "payment_required",
      title,
      short: title,
      tone: "danger",
      isOtariRefusal: missing,
      origin: missing ? "Refused by Otari" : "No reason recorded",
      copy: missing
        ? "Otari requires a price for this model. Configure its price before trying again."
        : "Check the payment requirement in the error details before trying again.",
      isMessageOpen: !missing,
    }
  }
  if (facts.errorCode !== null && BUDGET_CODES.has(facts.errorCode)) {
    return {
      ...base,
      kind: "budget",
      isOtariRefusal: true,
      title: "Spend limit reached",
      short: "Limit reached",
      tone: "danger",
      origin: "Refused by Otari, not the provider",
      copy: "A spend limit set in Otari refused this request. Raise the limit, or wait for its period to reset.",
      charge: NOT_CHARGED,
    }
  }
  if (facts.errorCode === "key_scope_missing") {
    return {
      ...base,
      kind: "forbidden",
      isOtariRefusal: true,
      title: "Missing key scope",
      short: "Missing scope",
      tone: "danger",
      origin: "Refused by Otari, not the provider",
      copy: "This API key isn't allowed to do something this request asks for. Edit the key in API keys and turn on the scope named below, or send the request without that tool.",
      charge: NOT_CHARGED,
      isMessageOpen: true,
    }
  }
  if (status === 403 && facts.errorCode !== "provider_credential_rejected") {
    const policy = [
      "country_not_supported",
      "user_blocked",
      "provider_filtered",
      "model_not_allowed",
    ].includes(facts.errorCode ?? "")
    const title = policy ? "Blocked by policy" : "Access denied"
    return {
      ...base,
      kind: "forbidden",
      title,
      short: title,
      tone: "danger",
      isOtariRefusal: policy,
      origin: policy ? "Refused by Otari" : "No reason recorded",
      copy: policy
        ? "Otari blocked this request. Check the organization’s access rules."
        : "Check the access restrictions for this request.",
      isMessageOpen: !policy,
    }
  }
  if (facts.errorCode === "rate_limited") {
    return {
      ...base,
      kind: "otari_rate_limited",
      isOtariRefusal: true,
      title: "Rate limited",
      short: "Rate limited",
      tone: "warning",
      origin: "Refused by Otari, not the provider",
      copy: "A rate limit set in Otari refused this request. It goes through again once the limit's window resets.",
    }
  }
  if (
    status === 429 ||
    (facts.errorCode !== null && RATE_LIMIT_CODES.has(facts.errorCode))
  ) {
    const fallback = answered(facts, "rate-limited")
    return {
      ...base,
      kind: "rate_limited",
      title: "Rate limited",
      short: "Rate limited",
      tone: "warning",
      origin: fallback?.origin ?? fromProvider,
      copy:
        fallback?.copy ??
        `${Provider} rate-limited this request, and no other provider answered it.`,
      charge: fallback?.charge ?? null,
      next: fallback
        ? `Move ${provider} down the provider order in Routing if it keeps happening.`
        : `Add another provider for ${facts.model ?? "this model"} in Routing, so Otari can fall back.`,
      action: { label: "Routing and provider settings", to: "routing" },
      isCatalogued: true,
    }
  }
  if (status === 412) {
    return {
      ...base,
      kind: "provider_account",
      title: "Provider account unavailable",
      short: "Account unavailable",
      tone: "danger",
      origin: fromProvider,
      copy: PROVIDER_ACCOUNT_COPY,
    }
  }
  if (status === 401 || facts.errorCode === "provider_credential_rejected") {
    return {
      ...base,
      kind: "credential",
      title: "Key rejected",
      short: "Key rejected",
      tone: "danger",
      origin: fromProvider,
      copy: `${Provider} rejected the credential this request was sent with. Check the provider key in Providers.`,
    }
  }
  if (facts.errorCode !== null && CONTEXT_CODES.has(facts.errorCode)) {
    return {
      ...base,
      kind: "context_too_long",
      title: "Context too long",
      short: "Context too long",
      tone: "danger",
      origin: fromProvider,
      copy: `The request was longer than ${facts.model ?? "the model"} accepts. Compact or shorten the conversation, or switch to a model with a larger context window.`,
    }
  }
  if (status !== null && status >= 400 && status < 500) {
    const fallback = answered(facts, "rejected")
    return {
      ...base,
      kind: "rejected",
      title: `Rejected by ${provider}`,
      short: "Provider rejected",
      tone: "danger",
      origin: fallback?.origin ?? fromProvider,
      copy:
        fallback?.copy ??
        `${Provider} rejected this request with HTTP ${status}.`,
      charge: fallback?.charge ?? null,
      next: hasMessage
        ? `Fix what ${provider}'s message names in your agent's request.`
        : `Move ${provider} down the provider order in Routing if it keeps happening.`,
      action: fallback
        ? { label: "Routing and provider settings", to: "routing" }
        : null,
      isMessageOpen: true,
      isCatalogued: true,
    }
  }
  if ((status !== null && status >= 500) || facts.provider) {
    const fallback = answered(facts, "failed on")
    return {
      ...base,
      kind: "provider_error",
      title: "Provider error",
      short: "Provider error",
      tone: "danger",
      origin: fallback?.origin ?? fromProvider,
      copy:
        fallback?.copy ??
        `${Provider} failed${status === null ? "" : ` with HTTP ${status}`}, and no other provider answered. This came from the provider, not from the request.`,
      charge: fallback?.charge ?? null,
      next: fallback
        ? `Move ${provider} down the provider order in Routing if it keeps happening.`
        : "Send the request again.",
      action: fallback
        ? { label: "Routing and provider settings", to: "routing" }
        : null,
      isMessageOpen: true,
      isCatalogued: true,
    }
  }
  if (status === null && !facts.provider) {
    return {
      ...base,
      kind: "not_sent",
      isOtariRefusal: true,
      title: "Not sent to a provider",
      short: "Not sent",
      tone: "danger",
      origin: "Stopped by Otari before any provider",
      copy: "Otari stopped this request before it reached a provider, so nothing was charged. It recorded no reason.",
      next: `Check that ${facts.model ?? "the model"} is listed in Models for this workspace, then send the request again.`,
    }
  }
  return {
    ...base,
    kind: "unknown",
    title: "Failed",
    short: "Failed",
    tone: "danger",
    origin: "Origin not recorded",
    copy: UNKNOWN_COPY,
    next: "Send the request again.",
    isMessageOpen: true,
  }
}

/** What a failure says beyond its class: the catalog's entry for it, or Otari's own next step. */
export interface FailureAdvice {
  /** The catalog's sentence of what went wrong; null where Otari's own copy says it. */
  explanation: string | null
  next: string | null
  /** The catalog entry it came from, if any. */
  entryId: string | null
}

export function adviceFor(
  failure: Failure,
  facts: FailureFacts,
  message: string,
): FailureAdvice {
  const own = { explanation: null, next: failure.next, entryId: null }
  if (!failure.isCatalogued) return own
  const match = lookUpError({
    provider: facts.provider,
    providerName: capitalized(providerName(facts.provider)),
    model: facts.model ?? null,
    status: facts.statusCode,
    code: facts.errorCode,
    message: htmlPageTitle(message) ?? message,
  })
  // A status-only entry knows less than a recovery does about what to change.
  if (!match || (match.isGeneric && failure.isRecovered)) return own
  return {
    explanation: match.isGeneric ? null : match.explanation,
    next: match.next,
    entryId: match.id,
  }
}

const RULES = new Intl.PluralRules("en-US")

/** "1 request", "2 requests". */
export function plural(count: number, one: string, many = `${one}s`): string {
  return `${count} ${RULES.select(count) === "one" ? one : many}`
}

/** A provider's message that is an HTML page rather than text, by its title. */
export function htmlPageTitle(message: string): string | null {
  const head = message.trimStart().slice(0, 200).toLowerCase()
  if (!head.startsWith("<!doctype html") && !head.startsWith("<html"))
    return null
  const title = /<title[^>]*>([^<]*)<\/title>/i.exec(message)
  return title?.[1]?.trim() || ""
}
