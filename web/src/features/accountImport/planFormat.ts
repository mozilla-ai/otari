// The import dialog's wording for the plan's own values: money, a limit's
// period, a masked key, coverage.

import type { ImportPlan, ImportPlanItem, LimitReset } from "@/client"
import {
  formatCost,
  formatNumber,
  formatUsdWhole,
} from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"

/** A decimal the gateway sent as a number or a string, as dollars. */
export function formatMoney(value: number | string | null | undefined): string {
  if (value === null || value === undefined || value === "") return "$0.00"
  const amount = Number(value)
  if (!Number.isFinite(amount)) return String(value)
  // Whole dollars read as a limit someone set, not as a cost.
  return Number.isInteger(amount) ? formatUsdWhole(amount) : formatCost(amount)
}

const PERIOD: Record<LimitReset, string> = {
  daily: "day",
  weekly: "week",
  monthly: "month",
}

/** `$50/month`, or `$50 in total` for a limit that never resets. */
export function formatLimit(
  limit: number | string | null | undefined,
  reset: LimitReset | null | undefined,
): string {
  const amount = formatMoney(limit)
  return reset ? `${amount}/${PERIOD[reset]}` : `${amount} in total`
}

/**
 * A masked key as the platform shows one, `••••a1b2`: the Providers table's
 * form, set in `text-mono-caption` where it stands on its own.
 */
export function maskedTail(label: string): string {
  return `••••${label.replace(/[^A-Za-z0-9]/g, "").slice(-4)}`
}

/** A provider key row by its provider, `OpenAI`; any other row by its title. */
export function providerName(item: ImportPlanItem): string {
  const detail = item.provider_key
  return detail
    ? providerDisplayName(detail.provider ?? detail.source_provider)
    : item.title
}

/** A provider key row by its provider and masked tail, `OpenAI ••••3f9a`. */
export function providerKeyName(item: ImportPlanItem): string {
  const label = item.provider_key?.label
  return label
    ? `${providerName(item)} ${maskedTail(label)}`
    : providerName(item)
}

/**
 * The provider-keys page's search that opens its price editor on a
 * `provider:model` id, or none for an id that names no provider.
 */
export function priceEditorSearch(model: string): { override?: string } {
  const colon = model.indexOf(":")
  return colon > 0 && colon < model.length - 1 ? { override: model } : {}
}

/**
 * Text from OpenRouter on one line, for anything written into a file, a
 * command or a prompt: a line break in a key name would otherwise start a line
 * of its own in the `.env` file, and a bidi control would reorder what it shows.
 */
export function oneLine(text: string): string {
  return text.replace(/[\p{Cc}\p{Cf}\u2028\u2029]+/gu, " ")
}

export function plural(count: number, one: string, many: string): string {
  return `${formatNumber(count)} ${count === 1 ? one : many}`
}

/** What each counted kind is called, one and many, for `plural`. */
export const NOUN: Record<
  Extract<ImportPlanItem["kind"], "key" | "budget" | "provider_key">,
  readonly [one: string, many: string]
> = {
  key: ["key", "keys"],
  budget: ["spend limit", "spend limits"],
  provider_key: ["provider key", "provider keys"],
}

type CoverageEntity = ImportPlan["coverage"]["read"][number]["entity"]

/** Where the read of `entity` stopped at its cap, the entry that says so. */
function capOf(plan: ImportPlan, entity: CoverageEntity) {
  return plan.coverage.not_read.find(
    (entry) => entry.entity === entity && entry.reason === "truncated",
  )
}

/** `a`, `a and b`, `a, b and c`. */
export function listed(parts: readonly string[]): string {
  if (parts.length <= 1) return parts.join("")
  return `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`
}

/**
 * What the scan found, in counts: "Found 1 key and its $50/month limit." or
 * "Found 3 keys in 2 workspaces, 2 spend limits and 1 provider key."
 */
export function foundLine(plan: ImportPlan): string {
  const keyItems = plan.items.filter((item) => item.kind === "key")
  const read = plan.coverage.read
  const readKeys = read
    .filter((entry) => entry.entity === "keys")
    .reduce((sum, entry) => sum + entry.count, 0)
  const keyCount = Math.max(readKeys, keyItems.length)
  const workspaces = new Set(
    read
      .filter((entry) => entry.entity === "keys" && entry.workspace)
      .map((entry) => entry.workspace),
  ).size
  const budgets = plan.items.filter((item) => item.kind === "budget")
  const providerKeys = Math.max(
    read
      .filter((entry) => entry.entity === "provider_keys")
      .reduce((sum, entry) => sum + entry.count, 0),
    plan.items.filter((item) => item.kind === "provider_key").length,
  )

  // A read stopped at its cap counts only the first ones, never the account.
  const counted = (
    entity: CoverageEntity,
    count: number,
    one: string,
    many: string,
  ) => {
    const cap = capOf(plan, entity)
    return cap
      ? `the first ${plural(count, one, many)}`
      : plural(count, one, many)
  }
  let keys = counted("keys", keyCount, ...NOUN.key)
  if (workspaces > 1)
    keys += ` in ${counted("workspaces", workspaces, "workspace", "workspaces")}`
  const [onlyBudget] = budgets
  const limits =
    keyCount === 1 && budgets.length === 1 && onlyBudget?.budget
      ? `its ${formatLimit(onlyBudget.budget.limit_usd, onlyBudget.budget.reset)} limit`
      : budgets.length > 0
        ? plural(budgets.length, ...NOUN.budget)
        : ""
  const parts = [
    keys,
    limits,
    providerKeys > 0
      ? counted("provider_keys", providerKeys, ...NOUN.provider_key)
      : "",
  ].filter((part) => part !== "")
  const capped = plan.coverage.not_read.some(
    (entry) => entry.reason === "truncated",
  )
  return `Found ${listed(parts)}.${capped ? " The rest stay at OpenRouter." : ""}`
}

const ENTITY: Record<CoverageEntity, string> = {
  keys: "keys",
  provider_keys: "provider keys",
  workspaces: "workspaces",
  credits: "credit balance",
  presets: "presets",
  guardrails: "guardrails",
  members: "members",
}

const NOT_READ_REASON: Partial<
  Record<ImportPlan["coverage"]["not_read"][number]["reason"], string>
> = {
  workspace_scoped_key: "this key reads one OpenRouter workspace",
  forbidden: "this key isn't allowed to",
}

/**
 * What the scan could not read for a reason the page says nowhere else, or
 * `""`. What Otari does not import yet is listed under Stays at OpenRouter,
 * and a read that stopped at its cap is said by `foundLine`.
 */
export function notReadLine(coverage: ImportPlan["coverage"]): string {
  const byReason = new Map<string, string[]>()
  for (const entry of coverage.not_read) {
    const reason = NOT_READ_REASON[entry.reason]
    if (!reason) continue
    byReason.set(reason, [
      ...(byReason.get(reason) ?? []),
      ENTITY[entry.entity],
    ])
  }
  const parts = [...byReason].map(
    ([reason, entities]) => `${listed(entities)} (${reason})`,
  )
  return parts.length > 0 ? `Couldn't read ${parts.join("; ")}.` : ""
}
