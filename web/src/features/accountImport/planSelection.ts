// What the operator has chosen on Review, and what that will create.
//
// The backend decides each row's status and whether it can be chosen at all;
// this module only keeps the choice consistent (a budget never travels without
// its key) and turns it into the apply request and the footer's label.

import type {
  FallbackKeySource,
  ImportPlan,
  ImportPlanItem,
  OpenRouterApplyRequest,
  OpenRouterKeyCheck,
} from "@/client"
import { listed, NOUN, plural, providerKeyName } from "./planFormat"

export type Selection = ReadonlySet<string>

/** The rows the plan pre-selects. */
export function initialSelection(plan: ImportPlan): Selection {
  return new Set(
    plan.items
      .filter((item) => item.selectable && item.default_selected)
      .map((item) => item.id),
  )
}

/**
 * Select or deselect one row, keeping dependencies whole: selecting a row
 * selects what it depends on, and deselecting one deselects what depends on it.
 */
export function toggleItem(
  plan: ImportPlan,
  selection: Selection,
  id: string,
  isSelected: boolean,
): Selection {
  const byId = new Map(plan.items.map((item) => [item.id, item]))
  const next = new Set(selection)
  if (isSelected) {
    const pending = [id]
    while (pending.length > 0) {
      const current = byId.get(pending.pop() ?? "")
      if (!current?.selectable || next.has(current.id)) continue
      next.add(current.id)
      pending.push(...(current.depends_on ?? []))
    }
    return next
  }
  const pending = [id]
  while (pending.length > 0) {
    const current = pending.pop() ?? ""
    if (!next.delete(current)) continue
    for (const item of plan.items) {
      if (item.depends_on?.includes(current)) pending.push(item.id)
    }
  }
  return next
}

/** A provider key row the operator can paste a secret into. */
export function isPasteable(item: ImportPlanItem): boolean {
  return (
    item.kind === "provider_key" &&
    item.selectable &&
    item.provider_key?.fit === "pasteable"
  )
}

/**
 * A pasteable provider key whose OpenRouter restrictions Otari cannot keep:
 * pasting it makes it usable by every workspace, so it needs saying yes to.
 */
export function needsOrgWideAck(item: ImportPlanItem): boolean {
  return (
    isPasteable(item) &&
    (item.provider_key?.restrictions_dropped ?? []).length > 0
  )
}

/**
 * The pasted provider-key secrets that will be sent: non-blank, and for a
 * restricted key only once organization-wide access is allowed.
 */
export function usableSecrets(
  plan: ImportPlan,
  secrets: Readonly<Record<string, string>>,
  acknowledged: ReadonlySet<string>,
): Record<string, string> {
  const usable: Record<string, string> = {}
  for (const item of plan.items) {
    const secret = (secrets[item.id] ?? "").trim()
    if (!isPasteable(item) || secret === "") continue
    if (needsOrgWideAck(item) && !acknowledged.has(item.id)) continue
    usable[item.id] = secret
  }
  return usable
}

/**
 * Selected restricted provider keys whose secret is pasted while
 * organization-wide access is not allowed: the secret would not be sent, so
 * the press waits until the operator allows it or clears the secret.
 */
export function unacknowledgedRows(
  plan: ImportPlan,
  selection: Selection,
  secrets: Readonly<Record<string, string>>,
  acknowledged: ReadonlySet<string>,
): ImportPlanItem[] {
  return plan.items.filter(
    (item) =>
      selection.has(item.id) &&
      needsOrgWideAck(item) &&
      !acknowledged.has(item.id) &&
      (secrets[item.id] ?? "").trim() !== "",
  )
}

/** `secrets` narrowed to the rows still selected. */
export function selectedSecrets(
  selection: Selection,
  secrets: Readonly<Record<string, string>>,
): Record<string, string> {
  return Object.fromEntries(
    Object.entries(secrets).filter(([id]) => selection.has(id)),
  )
}

export interface SelectionCounts {
  keys: number
  budgets: number
  /** Selected pasteable provider keys that have a secret, so will be created. */
  providerKeys: number
}

/** Whether the press creates `item`; a provider key only once it has a secret. */
export function isCreated(
  item: ImportPlanItem,
  selection: Selection,
  secrets: Readonly<Record<string, string>>,
): boolean {
  return (
    selection.has(item.id) &&
    !item.already_imported &&
    (item.kind === "key" ||
      item.kind === "budget" ||
      (isPasteable(item) && (secrets[item.id] ?? "").trim() !== ""))
  )
}

/** What the press will create. */
export function selectionCounts(
  plan: ImportPlan,
  selection: Selection,
  secrets: Readonly<Record<string, string>>,
): SelectionCounts {
  const created = plan.items.filter((item) =>
    isCreated(item, selection, secrets),
  )
  const count = (kind: ImportPlanItem["kind"]) =>
    created.filter((item) => item.kind === kind).length
  return {
    keys: count("key"),
    budgets: count("budget"),
    providerKeys: count("provider_key"),
  }
}

/**
 * The footer's primary: a verb and the main thing it makes, short enough for a
 * phone. "Create 5 keys", "Create 1 limit", "Connect OpenRouter", or "".
 */
export function actionLabel(
  counts: SelectionCounts,
  turnsOnFallback: boolean,
): string {
  if (counts.keys > 0) return `Create ${plural(counts.keys, ...NOUN.key)}`
  if (counts.budgets > 0)
    return `Create ${plural(counts.budgets, "limit", "limits")}`
  if (counts.providerKeys > 0)
    return `Add ${plural(counts.providerKeys, ...NOUN.provider_key)}`
  return turnsOnFallback ? "Connect OpenRouter" : ""
}

/**
 * Review's headline: what the press does, in one sentence. "Create 3 keys and
 * 2 spend limits in Default workspace.", "Connect OpenRouter.", or "" when
 * nothing is chosen.
 */
export function outcomeLine(
  counts: SelectionCounts,
  workspaceName: string,
  turnsOnFallback: boolean,
): string {
  const inWorkspace = listed(
    [
      counts.keys > 0 ? plural(counts.keys, ...NOUN.key) : "",
      counts.budgets > 0 ? plural(counts.budgets, ...NOUN.budget) : "",
    ].filter((part) => part !== ""),
  )
  const placed =
    inWorkspace && workspaceName
      ? `${inWorkspace} in ${workspaceName}`
      : inWorkspace
  const providerKeys =
    counts.providerKeys > 0
      ? plural(counts.providerKeys, ...NOUN.provider_key)
      : ""
  const made = listed([placed, providerKeys].filter((part) => part !== ""))
  if (made) return `Create ${made}.`
  return turnsOnFallback ? "Connect OpenRouter." : ""
}

/** The answer to "How should Otari reach models?", as chosen. */
export interface FallbackChoice {
  enabled: boolean
  keySource: FallbackKeySource
  dedicatedKey: string
  /** The dedicated key's check, once it has answered for `dedicatedKey`. */
  dedicatedCheck: OpenRouterKeyCheck | undefined
}

/**
 * Connect OpenRouter unless the destination workspace already reaches a
 * model, in which case the default is to use what it reaches.
 */
export function initialFallback(plan: ImportPlan): FallbackChoice {
  const { fallback } = plan
  return {
    enabled: !fallback.already_configured && !hasConnectedProviders(plan),
    keySource: fallback.pasted_key_usable ? "pasted" : "dedicated",
    dedicatedKey: "",
    dedicatedCheck: undefined,
  }
}

/** Whether the fallback, as chosen, will be sent with a key the server can use. */
function fallbackReady(plan: ImportPlan, choice: FallbackChoice): boolean {
  if (plan.fallback.already_configured || !choice.enabled) return true
  if (choice.keySource === "pasted") return plan.fallback.pasted_key_usable
  return choice.dedicatedCheck?.usable_for_fallback === true
}

/** Whether this apply turns the fallback on (it may be on already). */
export function turnsOnFallback(
  plan: ImportPlan,
  choice: FallbackChoice,
): boolean {
  return !plan.fallback.already_configured && choice.enabled
}

/** The masked label of the OpenRouter key the fallback would store. */
export function fallbackKeyLabel(
  plan: ImportPlan,
  choice: FallbackChoice,
): string {
  return choice.keySource === "pasted"
    ? (plan.fallback.pasted_key?.label ?? "")
    : (choice.dedicatedCheck?.label ?? "")
}

/**
 * Whether the destination workspace already reaches a model without the
 * import: what offers "Use providers already connected to Otari" and makes it
 * the default.
 */
export function hasConnectedProviders(plan: ImportPlan): boolean {
  return Boolean(plan.reachable_now)
}

/** The answer to "How should Otari reach models?". */
export type Route = "openrouter" | "providers" | "keys_only"

export function routeOf(plan: ImportPlan, choice: FallbackChoice): Route {
  if (choice.enabled) return "openrouter"
  return hasConnectedProviders(plan) ? "providers" : "keys_only"
}

/**
 * Whether the press leaves the new keys with nothing to call: no OpenRouter
 * route, no provider already connected and none pasted here.
 */
export function leavesNoRoute(
  plan: ImportPlan,
  choice: FallbackChoice,
  usable: Readonly<Record<string, string>>,
): boolean {
  return (
    !plan.fallback.already_configured &&
    routeOf(plan, choice) === "keys_only" &&
    Object.keys(usable).length === 0
  )
}

/** The choices made on one review, which a rescan of the same setup keeps. */
export interface ReviewChoices {
  selection: Selection
  secrets: Readonly<Record<string, string>>
  acknowledged: ReadonlySet<string>
  fallback: FallbackChoice
}

/**
 * The facts about a plan that decide what an apply creates and what the
 * operator agreed to, and nothing a rescan changes on its own (the plan id,
 * how much a key has used since).
 */
function contentKey(plan: ImportPlan): string {
  const items = plan.items
    .map((item) =>
      JSON.stringify([
        item.id,
        item.kind,
        item.status,
        item.selectable,
        item.default_selected,
        item.already_imported,
        [...(item.depends_on ?? [])].sort(),
        item.key?.expired ?? null,
        item.budget
          ? [item.budget.key_item_id, item.budget.limit_usd, item.budget.reset]
          : null,
        item.provider_key
          ? [
              item.provider_key.provider ?? null,
              item.provider_key.fit,
              [...(item.provider_key.restrictions_dropped ?? [])].sort(),
              (item.provider_key.allowed_models ?? []).map(
                (model) => `${model.before}>${model.after}`,
              ),
            ]
          : null,
      ]),
    )
    .sort()
  const { fallback } = plan
  return JSON.stringify([
    items,
    fallback.already_configured,
    fallback.pasted_key_usable,
    plan.reachable_now ?? null,
  ])
}

/**
 * Whether two plans read the same setup: the same rows in the same state and
 * the same routing facts. Only then are the choices made on one kept for the
 * other.
 */
export function samePlanContent(a: ImportPlan, b: ImportPlan): boolean {
  return contentKey(a) === contentKey(b)
}

interface ReviewFooter {
  isDisabled: boolean
  /** Nothing is chosen that the press would create or connect. */
  isEmpty: boolean
  label: string
  /** What the press creates, or why it can't be pressed yet. */
  summary: string
  tone: "default" | "warning"
}

/**
 * Review's footer: the primary's label, whether it may be pressed, and the
 * line beside it. A held press always says why.
 * "Creates 3 keys · 2 limits · OpenRouter route".
 */
export function reviewFooter(
  plan: ImportPlan,
  selection: Selection,
  secrets: Readonly<Record<string, string>>,
  fallback: FallbackChoice,
  acknowledged: ReadonlySet<string>,
): ReviewFooter {
  const usable = selectedSecrets(
    selection,
    usableSecrets(plan, secrets, acknowledged),
  )
  const withFallback = turnsOnFallback(plan, fallback)
  const counts = selectionCounts(plan, selection, usable)
  const label = actionLabel(counts, withFallback)
  const waiting = unacknowledgedRows(plan, selection, secrets, acknowledged)
  if (waiting.length > 0) {
    const names = waiting.map(providerKeyName)
    return {
      isDisabled: true,
      isEmpty: false,
      label: label || "Create keys",
      summary: `Allow organization-wide access for ${names.join(", ")}, or clear ${waiting.length === 1 ? "its key" : "their keys"}.`,
      tone: "warning",
    }
  }
  if (label === "") {
    return {
      isDisabled: true,
      isEmpty: true,
      label: "Create keys",
      summary: "Select at least one key.",
      tone: "default",
    }
  }
  if (!fallbackReady(plan, fallback)) {
    return {
      isDisabled: true,
      isEmpty: false,
      label,
      summary: plan.fallback.pasted_key_usable
        ? "Check the separate OpenRouter key, or pick another route."
        : "Add a regular OpenRouter key, or pick another route.",
      tone: "default",
    }
  }
  const parts = [
    counts.keys > 0 ? plural(counts.keys, ...NOUN.key) : "",
    counts.budgets > 0 ? plural(counts.budgets, "limit", "limits") : "",
    counts.providerKeys > 0
      ? plural(counts.providerKeys, ...NOUN.provider_key)
      : "",
  ].filter((part) => part !== "")
  const created = parts.length > 0 ? `Creates ${parts.join(" · ")}` : ""
  if (leavesNoRoute(plan, fallback, usable)) {
    return {
      isDisabled: false,
      isEmpty: false,
      label,
      summary: [created, "No model route yet"]
        .filter((part) => part !== "")
        .join(" · "),
      tone: "warning",
    }
  }
  return {
    isDisabled: false,
    isEmpty: false,
    label,
    summary: created
      ? [created, withFallback ? "OpenRouter route" : ""]
          .filter((part) => part !== "")
          .join(" · ")
      : "Connects OpenRouter for requests",
    tone: "default",
  }
}

/** The apply request for this choice. Secrets go only for selected pasteable rows. */
export function buildApplyRequest({
  plan,
  selection,
  secrets,
  fallback,
  token,
  acknowledged,
}: {
  plan: ImportPlan
  selection: Selection
  secrets: Readonly<Record<string, string>>
  fallback: FallbackChoice
  /** The key pasted on Connect, sent again only as the fallback's own key. */
  token: string
  /** Restricted provider keys whose organization-wide access was allowed. */
  acknowledged: ReadonlySet<string>
}): OpenRouterApplyRequest {
  const selected = plan.items.filter((item) => selection.has(item.id))
  const providerKeySecrets = selectedSecrets(
    selection,
    usableSecrets(plan, secrets, acknowledged),
  )
  const isEnabled = turnsOnFallback(plan, fallback)
  // Only with the row's secret: an id sent alone is refused.
  const acknowledgedRestrictions = selected
    .filter((item) => needsOrgWideAck(item) && item.id in providerKeySecrets)
    .map((item) => item.id)
  return {
    plan_id: plan.plan_id,
    selected_item_ids: selected.map((item) => item.id),
    provider_key_secrets: providerKeySecrets,
    ...(acknowledgedRestrictions.length > 0
      ? { acknowledged_restrictions: acknowledgedRestrictions }
      : {}),
    fallback: isEnabled
      ? {
          enabled: true,
          key_source: fallback.keySource,
          api_key:
            fallback.keySource === "pasted"
              ? token
              : fallback.dedicatedKey.trim(),
        }
      : { enabled: false },
  }
}
