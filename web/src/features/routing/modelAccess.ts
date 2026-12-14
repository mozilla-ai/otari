/**
 * Which offerings a policy can reserve, and what saving a change would do.
 *
 * Pure, so the merge of what a policy declares with what the gateway stored,
 * and the warning a change owes existing callers, are tested on their own.
 */

import type {
  ModelAccessEntry,
  ModelAccessMode,
  ModelAccessUpdate,
} from "@/shared/api/modelAccess"

import { fallthroughOf, isRouted, type PolicyDraft } from "./policyDraft"

export interface AccessRow {
  selector: string
  /** Where the policy uses it, or "" once the policy no longer declares it. */
  role: string
  stored: ModelAccessMode
  /** Other policies of the workspace that may reach it while it is reserved. */
  others: string[]
}

/** Every distinct model the policy can send a request to, in plan order. */
export function declaredCandidates(
  draft: PolicyDraft,
): { selector: string; role: string }[] {
  const entries: { selector: string; role: string }[] = isRouted(draft)
    ? [
        { selector: fallthroughOf(draft), role: "Default" },
        ...draft.pool.models.map((selector) => ({ selector, role: "Pool" })),
      ]
    : [{ selector: draft.target, role: "Main model" }]
  entries.push(
    ...draft.tierDowns.map((tier) => ({
      selector: tier.target,
      role: "Budget tier-down",
    })),
    ...draft.backups.map((selector, index) => ({
      selector,
      role: `Backup ${index + 1}`,
    })),
  )
  const seen = new Set<string>()
  return entries.flatMap(({ selector, role }) => {
    const trimmed = selector.trim()
    if (trimmed === "" || seen.has(trimmed)) return []
    seen.add(trimmed)
    return [{ selector: trimmed, role }]
  })
}

/**
 * The rows the section edits: each declared model, then any offering still
 * reserved for the workspace that the policy has since stopped declaring, so
 * that releasing it stays an explicit act rather than a silent loss.
 */
export function accessRows(
  name: string,
  draft: PolicyDraft,
  entries: readonly ModelAccessEntry[],
): AccessRow[] {
  const bySelector = new Map(entries.map((entry) => [entry.selector, entry]))
  const declared = declaredCandidates(draft)
  const rows: AccessRow[] = declared.map(({ selector, role }) => {
    const entry = bySelector.get(selector)
    return {
      selector,
      role,
      stored: entry?.access ?? "direct",
      others: (entry?.allowed_policies ?? []).filter((one) => one !== name),
    }
  })
  const named = new Set(declared.map((candidate) => candidate.selector))
  for (const entry of entries) {
    if (named.has(entry.selector) || entry.access !== "policy_only") continue
    rows.push({
      selector: entry.selector,
      role: "",
      stored: entry.access,
      others: entry.allowed_policies.filter((one) => one !== name),
    })
  }
  return rows
}

/** `choices` over the stored values: what each row would be once saved. */
export function effectiveAccess(
  row: AccessRow,
  choices: Readonly<Record<string, ModelAccessMode>>,
): ModelAccessMode {
  return choices[row.selector] ?? row.stored
}

/** The offerings a save would start refusing, and the ones it would open. */
export function accessImpact(
  rows: readonly AccessRow[],
  choices: Readonly<Record<string, ModelAccessMode>>,
): { restricting: string[]; releasing: string[] } {
  const restricting: string[] = []
  const releasing: string[] = []
  for (const row of rows) {
    const next = effectiveAccess(row, choices)
    if (next === row.stored) continue
    if (next === "policy_only") restricting.push(row.selector)
    else releasing.push(row.selector)
  }
  return { restricting, releasing }
}

/** The write: every row, with the access it would have once saved. */
export function accessUpdate(
  rows: readonly AccessRow[],
  choices: Readonly<Record<string, ModelAccessMode>>,
): ModelAccessUpdate {
  return {
    models: rows.map((row) => ({
      selector: row.selector,
      access: effectiveAccess(row, choices),
    })),
  }
}

/**
 * The policies a reserved offering can be reached through, this one first
 * while it still declares the offering.
 */
export function reachablePolicies(name: string, row: AccessRow): string[] {
  return row.role === "" ? row.others : [name, ...row.others]
}
