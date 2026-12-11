// What Done lists while the apply runs, and what each line says once the
// apply has answered. A finished line reads from the result, not from
// the request, so a provider key whose connection test failed is never ticked.

import type { ImportItemKind, ImportResult } from "@/client"
import { listed, maskedTail, NOUN, plural } from "./planFormat"
import type { SelectionCounts } from "./planSelection"

type CountedKind = Extract<ImportItemKind, "key" | "budget" | "provider_key">

export type ApplyStep =
  | { kind: CountedKind; count: number }
  | { kind: "fallback"; label: string }

type StepState = "running" | "done" | "failed"

const VERB: Record<CountedKind, [running: string, done: string]> = {
  key: ["Creating", "Created"],
  budget: ["Setting", "Set"],
  provider_key: ["Storing", "Stored"],
}

/**
 * The steps an apply will take, in the order Done lists them: what it creates,
 * then the OpenRouter route when it connects one, with that key's label.
 */
export function applySteps(
  { keys, budgets, providerKeys }: SelectionCounts,
  fallbackLabel: string | undefined,
): ApplyStep[] {
  const counted: [CountedKind, number][] = [
    ["key", keys],
    ["budget", budgets],
    ["provider_key", providerKeys],
  ]
  const steps: ApplyStep[] = counted
    .filter(([, count]) => count > 0)
    .map(([kind, count]) => ({ kind, count }))
  if (fallbackLabel !== undefined)
    steps.push({ kind: "fallback", label: fallbackLabel })
  return steps
}

/** Whether requests can go through OpenRouter after this apply. */
export function connectedOpenRouter(result: ImportResult): boolean {
  const { outcome } = result.fallback
  return outcome === "created" || outcome === "already_configured"
}

/** One step's line: running until the apply answers, then what it did. */
export function stepLine(
  step: ApplyStep,
  result: ImportResult | undefined,
): { state: StepState; text: string } {
  if (step.kind === "fallback") {
    const key = maskedTail(step.label)
    if (!result)
      return {
        state: "running",
        text: `Connecting OpenRouter for requests (${key})`,
      }
    return connectedOpenRouter(result)
      ? { state: "done", text: `Requests can go through OpenRouter (${key})` }
      : { state: "failed", text: "OpenRouter wasn't connected for requests" }
  }
  const [running, done] = VERB[step.kind]
  if (!result) {
    return {
      state: "running",
      text: `${running} ${plural(step.count, ...NOUN[step.kind])}`,
    }
  }
  const outcomes = result.results.filter((entry) => entry.kind === step.kind)
  const failed = outcomes.filter((entry) => entry.outcome === "failed").length
  // A provider key skipped is one nobody pasted, which this step never counted.
  const skipped =
    step.kind === "provider_key"
      ? 0
      : outcomes.filter((entry) => entry.outcome === "skipped").length
  // Stored by an earlier apply of the same plan, which a retry reports as such.
  const already = outcomes.filter(
    (entry) => entry.outcome === "already_imported",
  ).length
  const succeeded = Math.max(0, step.count - failed - skipped - already)
  const misses = [
    already > 0 ? `${already} already in Otari` : "",
    failed > 0 ? `${failed} failed` : "",
    skipped > 0 ? `${skipped} skipped` : "",
  ].filter((part) => part !== "")
  const state: StepState = failed > 0 ? "failed" : "done"
  if (succeeded > 0) {
    const text = [`${done} ${plural(succeeded, ...NOUN[step.kind])}`, ...misses]
    return { state, text: text.join(", ") }
  }
  if (already > 0 && failed === 0 && skipped === 0) {
    return {
      state,
      text: `${plural(already, ...NOUN[step.kind])} already in Otari`,
    }
  }
  if (misses.length > 1) {
    const [, many] = NOUN[step.kind]
    return {
      state,
      text: `${many.charAt(0).toUpperCase()}${many.slice(1)}: ${misses.join(", ")}`,
    }
  }
  return {
    state,
    text: `${plural(failed + skipped, ...NOUN[step.kind])} ${failed > 0 ? "failed" : "skipped"}`,
  }
}

/**
 * What the apply did, in one line: what it made, then what failed.
 * "Created 3 keys and set 2 spend limits. 1 provider key failed."
 */
export function resultSummary(result: ImportResult): string {
  const count = (kind: ImportItemKind, outcome: string) =>
    result.results.filter(
      (entry) => entry.kind === kind && entry.outcome === outcome,
    ).length
  const keys = result.created_keys.length
  const budgets = count("budget", "created")
  const providerKeys = count("provider_key", "created")
  const parts = [
    keys > 0 ? `created ${plural(keys, ...NOUN.key)}` : "",
    budgets > 0 ? `set ${plural(budgets, ...NOUN.budget)}` : "",
    providerKeys > 0
      ? `stored ${plural(providerKeys, ...NOUN.provider_key)}`
      : "",
    result.fallback.outcome === "created"
      ? `connected OpenRouter for requests${result.fallback.label ? ` (${maskedTail(result.fallback.label)})` : ""}`
      : "",
  ].filter((part) => part !== "")
  const failures = [
    ...(["key", "budget", "provider_key"] as const).map((kind) => {
      const failed = count(kind, "failed")
      return failed > 0 ? `${plural(failed, ...NOUN[kind])} failed` : ""
    }),
    result.fallback.outcome === "failed"
      ? "OpenRouter wasn't connected for requests"
      : "",
  ].filter((part) => part !== "")
  const made =
    parts.length === 0 ? "Nothing new was created." : sentence(listed(parts))
  return failures.length === 0
    ? made
    : `${made} ${sentence(failures.join(", "))}`
}

/**
 * Whether the steps would only repeat `resultSummary`: a lone step, unless it
 * met what the summary leaves out (already in Otari, skipped, already connected).
 */
export function stepsRepeatSummary(
  steps: readonly ApplyStep[],
  result: ImportResult,
): boolean {
  const [step] = steps
  if (step === undefined || steps.length > 1) return false
  if (step.kind === "fallback")
    return result.fallback.outcome !== "already_configured"
  // A skipped provider key is one nobody pasted, which the step never counted.
  const unsaid =
    step.kind === "provider_key"
      ? ["already_imported"]
      : ["already_imported", "skipped"]
  return !result.results.some(
    (entry) => entry.kind === step.kind && unsaid.includes(entry.outcome),
  )
}

function sentence(text: string): string {
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}.`
}
