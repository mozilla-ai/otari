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
  approved: boolean
  inheritedFrom?: string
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
  const seen = new Set<string>()
  const rows: AccessRow[] = declared.flatMap(({ selector, role }) => {
    const entry = bySelector.get(selector)
    const offering = entry?.canonical_selector ?? selector
    if (seen.has(offering)) return []
    seen.add(offering)
    return [
      {
        selector,
        role,
        stored: entry?.access ?? "direct",
        approved: entry?.allowed_policies.includes(name) ?? false,
        inheritedFrom: entry?.inherited_from ?? undefined,
        others: (entry?.allowed_policies ?? []).filter((one) => one !== name),
      },
    ]
  })
  for (const entry of entries) {
    const offering = entry.canonical_selector ?? entry.selector
    if (seen.has(offering) || entry.access !== "policy_only") continue
    seen.add(offering)
    rows.push({
      selector: entry.selector,
      role: "",
      stored: entry.access,
      approved: false,
      inheritedFrom: entry.inherited_from ?? undefined,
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
): { restricting: string[]; releasing: string[]; granting: string[] } {
  const restricting: string[] = []
  const releasing: string[] = []
  const granting: string[] = []
  for (const { selector, access } of accessUpdate(rows, choices).models) {
    const row = rows.find((entry) => entry.selector === selector)
    if (access === "direct") releasing.push(selector)
    else if (row?.stored === "policy_only") granting.push(selector)
    else restricting.push(selector)
  }
  return { restricting, releasing, granting }
}

/** Send only deliberate changes. Reserving a model also approves this policy. */
export function accessUpdate(
  rows: readonly AccessRow[],
  choices: Readonly<Record<string, ModelAccessMode>>,
): ModelAccessUpdate {
  return {
    models: rows.flatMap((row) => {
      const access = choices[row.selector]
      const grant = access === "policy_only" && !row.approved && row.role !== ""
      return access !== undefined && (access !== row.stored || grant)
        ? [{ selector: row.selector, access }]
        : []
    }),
  }
}

/**
 * The policies a reserved offering can be reached through, this one first
 * while it still declares the offering.
 */
export function reachablePolicies(
  name: string,
  row: AccessRow,
  approving = false,
): string[] {
  return row.role !== "" && (row.approved || approving)
    ? [name, ...row.others]
    : row.others
}
