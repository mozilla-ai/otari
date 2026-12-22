import type { UsageEntry } from "@/client"
import { formatRate } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import {
  findPricingSelector,
  formatLatencyCell,
  formatUSD,
  type GroupOutcome,
  isSkippedAttempt,
} from "./activityModel"

// How a served request left its plan's first choice, in words. The gateway sets
// `routing_move` only when that cost more or cannot be compared, so every helper
// here describes a row worth a second look.

type RoutingPlanRecord = NonNullable<UsageEntry["routing_plan"]>
export type PlanRates = NonNullable<RoutingPlanRecord["first_choice_rates"]>
export type RoutingMove = NonNullable<UsageEntry["routing_move"]>
export type MoveTone = "warning" | "info"

// Model ids carry colons of their own (`ft:gpt-4o-mini:org:...`), so only the
// first one separates the instance.
export function splitSelector(selector: string): {
  instance: string
  model: string
} {
  const colon = selector.indexOf(":")
  return colon < 0
    ? { instance: selector, model: selector }
    : { instance: selector.slice(0, colon), model: selector.slice(colon + 1) }
}

// One model across the plan reads as a choice of provider; several models read
// as a choice of model, which is what changed.
export function offeringLabel(selector: string, sameModel: boolean): string {
  const { instance, model } = splitSelector(selector)
  return sameModel ? providerDisplayName(instance) : model
}

const PLAN_REASONS: Record<string, string> = {
  first_choice: "first choice",
  pinned: "answered last, kept for its cache",
  behind_pin: "skipped to keep the cache",
  behind_own_key: "your own key went first",
  cooling: "cooling down after failures",
  refused: "refused recent requests",
  unpriced: "no price on file",
  own_key: "your own key goes first",
  region: "outside your region",
  ranked: "next by price",
}

export function describePlanReason(
  reason: string | null | undefined,
): string | null {
  if (!reason) return null
  return PLAN_REASONS[reason] ?? reason.replaceAll("_", " ")
}

export function formatRates(rates: PlanRates | null | undefined): string {
  if (!rates) return "no price"
  return `${formatRate(rates.input_per_million)} / ${formatRate(rates.output_per_million)}`
}

// A null cost is a missing price, which "$0.00" would pass off as free.
export function formatCostOrNoPrice(cost: number | null): string {
  return cost === null ? "no price" : formatUSD(cost)
}

// A policy plan always records `same_model: false`, even when its targets serve
// one model from different providers.
export function isSameModel(entry: UsageEntry): boolean {
  const plan = entry.routing_plan
  if (plan?.same_model) return true
  return (
    !!plan?.first_choice &&
    splitSelector(plan.first_choice).model ===
      splitSelector(findPricingSelector(entry)).model
  )
}

export function servedLabel(entry: UsageEntry): string {
  return offeringLabel(findPricingSelector(entry), isSameModel(entry))
}

export function firstChoiceLabel(entry: UsageEntry): string | null {
  const firstChoice = entry.routing_plan?.first_choice
  return firstChoice ? offeringLabel(firstChoice, isSameModel(entry)) : null
}

// What the request paid over the first choice's rates for the same tokens, only
// when both sides are priced and it paid more.
export function costOverFirstChoice(entry: UsageEntry): number | null {
  if (entry.cost === null || entry.first_choice_cost == null) return null
  const delta = entry.cost - entry.first_choice_cost
  return delta > 0 ? delta : null
}

// The attempt the request fell back from: the first choice's own row when the
// group holds it, else the earliest attempt that failed.
export function findFailedAttempt(
  entry: UsageEntry,
  groupRows: readonly UsageEntry[],
): UsageEntry | undefined {
  const failed = groupRows
    .filter(
      (row) =>
        row.id !== entry.id &&
        row.request_group_id === entry.request_group_id &&
        row.status === "absorbed" &&
        !isSkippedAttempt(row),
    )
    .sort((a, b) => (a.attempt_position ?? 0) - (b.attempt_position ?? 0))
  const firstChoice = entry.routing_plan?.first_choice
  return (
    failed.find((row) => findPricingSelector(row) === firstChoice) ?? failed[0]
  )
}

function attemptProvider(row: UsageEntry): string {
  return row.provider
    ? providerDisplayName(row.provider)
    : findPricingSelector(row)
}

// The failed attempt by what differs across the plan: its provider when every
// offering serves one model, else its model.
function attemptName(entry: UsageEntry, failed: UsageEntry): string {
  return isSameModel(entry)
    ? attemptProvider(failed)
    : splitSelector(findPricingSelector(failed)).model
}

export function attemptLinkLabel(entry: UsageEntry, failed: UsageEntry) {
  return `See ${attemptName(entry, failed)}'s attempt`
}

export interface MoveBanner {
  tone: MoveTone
  title: string
  body: string
}

function describeCost(entry: UsageEntry, firstChoice: string | null): string {
  if (!isSameModel(entry))
    return `${entry.cost === null ? "Otari has no price for this request." : `It cost ${formatUSD(entry.cost)}.`} Models use different numbers of tokens, so Otari can’t compare costs.`
  if (entry.cost === null) {
    const unpriced = `Otari has no price on file for ${servedLabel(entry)}`
    return entry.first_choice_cost == null || !firstChoice
      ? `${unpriced}.`
      : `${unpriced}. At ${firstChoice}'s rates it would have cost ${formatUSD(entry.first_choice_cost)}.`
  }
  const paid = `It cost ${formatUSD(entry.cost)}`
  if (entry.first_choice_cost == null || !firstChoice) return `${paid}.`
  const extra = entry.cost - entry.first_choice_cost
  return extra > 0
    ? `${paid}, ${formatUSD(extra)} more than at ${firstChoice}'s rates.`
    : `${paid}; at ${firstChoice}'s rates it would have cost ${formatUSD(entry.first_choice_cost)}.`
}

function describeFailure(entry: UsageEntry, failed: UsageEntry): string {
  const name = attemptName(entry, failed)
  const what =
    failed.status_code === null
      ? `${name} failed`
      : `${name} returned HTTP ${failed.status_code}`
  // `latency_ms` runs from the start of the request, so it is the attempt's own
  // duration only for the attempt that went first.
  const after =
    (failed.attempt_position ?? 1) === 1 && failed.latency_ms !== null
      ? ` after ${formatLatencyCell(failed.latency_ms)}`
      : ""
  return `${what}${after}.`
}

// Why the ranker put the served offering ahead of a first choice that did not fail.
function describeReroute(
  entry: UsageEntry,
  firstChoice: string,
  served: string,
) {
  const plan = entry.routing_plan
  // A first choice past the candidate limit is only among the dropped.
  const reason = [...(plan?.attempts ?? []), ...(plan?.dropped ?? [])].find(
    (candidate) => candidate.selector === plan?.first_choice,
  )?.reason
  switch (reason) {
    case "cooling":
      return `${firstChoice} was cooling down after recent failures, so ${served} answered.`
    case "refused":
      return `${firstChoice} refused recent requests, so ${served} answered.`
    case "region":
      return `${firstChoice} is outside your region, so ${served} answered.`
    case "behind_own_key":
      return `Your own key for ${served} goes first, so it answered.`
    default:
      return `Nothing failed: ${served} ranked ahead of ${firstChoice}.`
  }
}

export function describeMoveBanner(
  entry: UsageEntry,
  failed: UsageEntry | undefined,
): MoveBanner | null {
  const move = entry.routing_move
  if (!move) return null
  const served = servedLabel(entry)
  const firstChoice = firstChoiceLabel(entry)
  const cost = describeCost(entry, firstChoice)
  if (move === "fallback") {
    // The attempt that failed, which is not the first choice when a pin or a
    // cooldown put another offering first.
    const from = failed ? attemptName(entry, failed) : null
    return {
      tone: "warning",
      title: from
        ? `${from} failed, so ${served} answered`
        : `${served} answered after routing moved on`,
      body: failed ? `${describeFailure(entry, failed)} ${cost}` : cost,
    }
  }
  if (move === "pinned") {
    return {
      tone: "info",
      title: `Stayed on ${served}`,
      body: `${served} answered this session's last request, so this one stayed there to reuse its prompt cache${
        firstChoice ? ` instead of going back to ${firstChoice}` : ""
      }. ${cost} The next request stays there too while ${served} keeps answering.`,
    }
  }
  return {
    tone: "info",
    title: firstChoice
      ? `${served} answered instead of ${firstChoice}`
      : `${served} answered`,
    body: firstChoice
      ? `${describeReroute(entry, firstChoice, served)} ${cost}`
      : cost,
  }
}

export interface MoveSentence {
  tone: MoveTone
  lead: string
  rest: string
}

// The Routing column's line for a row that left its first choice. `outcome`
// supplies the first choice's status code when its row is on hand.
export function describeMoveSentence(
  entry: UsageEntry,
  outcome: GroupOutcome | null,
): MoveSentence | null {
  const move = entry.routing_move
  if (!move) return null
  const served = servedLabel(entry)
  const firstChoice = firstChoiceLabel(entry)
  if (move === "fallback") {
    const failure = outcome?.failures?.[0]
    const name = failure
      ? offeringLabel(failure.selector, isSameModel(entry))
      : firstChoice
    const code = failure?.statusCode
    const from = name
      ? ` from ${name}${code == null ? "" : ` (HTTP ${code})`}`
      : ""
    return { tone: "warning", lead: "Fell back", rest: `${from} to ${served}` }
  }
  if (move === "pinned") {
    return {
      tone: "info",
      lead: "Stayed",
      rest: ` on ${served} for its cache${firstChoice ? `, not ${firstChoice}` : ""}`,
    }
  }
  return {
    tone: "info",
    lead: "Sent",
    rest: firstChoice
      ? ` to ${served} instead of ${firstChoice}`
      : ` to ${served}`,
  }
}

// A failed attempt another one recovered: a fallback, not a failed request. Only
// once the group's served attempt is known, since a request can also end in an
// error after it.
export function describeRecoveredSentence(
  entry: UsageEntry,
  outcome: GroupOutcome | null,
): MoveSentence | null {
  if (
    entry.status !== "absorbed" ||
    isSkippedAttempt(entry) ||
    !outcome?.servedBy
  )
    return null
  const from = findPricingSelector(entry)
  const [failedAt, servedAt] = [
    splitSelector(from),
    splitSelector(outcome.servedBy),
  ]
  // Provider names tell two offerings of one model apart; nothing else does.
  const sameModel =
    failedAt.model === servedAt.model && failedAt.instance !== servedAt.instance
  const code = entry.status_code === null ? "" : ` (HTTP ${entry.status_code})`
  const name = `${offeringLabel(from, sameModel)}${code}`
  const to = ` to ${offeringLabel(outcome.servedBy, sameModel)}`
  return {
    tone: "warning",
    lead: "Fell back",
    rest: ` from ${name}${to}`,
  }
}
