import type {
  OrganizationMember,
  OrganizationSpendCeiling,
  WorkspaceBudgetDefault,
} from "@/client"
import { listNames } from "@/features/organization/roles"

/**
 * Where else a workspace's default budget sets a limit: the workspace's own
 * total, other workspaces that hand it out or cap someone with it, and limits
 * on a key or across the organization.
 * A default holds a budget, not an amount, so changing one changes them all.
 */
export function budgetSharedWith({
  budgetId,
  workspaceId,
  defaults,
  ceilings,
  members,
  workspaceName,
}: {
  budgetId: string
  /** The workspace whose default is being changed. */
  workspaceId: string
  defaults: readonly { workspaceId: string; default: WorkspaceBudgetDefault }[]
  ceilings: readonly OrganizationSpendCeiling[]
  members: readonly OrganizationMember[]
  workspaceName: (id: string) => string
}): SharedBudget {
  const placementWorkspace = new Map<string, string>()
  for (const member of members) {
    for (const place of member.workspaces ?? []) {
      placementWorkspace.set(place.workspace_member_id, place.workspace_id)
    }
  }
  const others = new Set<string>()
  let otherLimits = 0
  let isOwnTotal = false
  let ownProviderDefaults = 0
  for (const row of defaults) {
    if (row.default.budget_id !== budgetId) continue
    if (row.workspaceId !== workspaceId) others.add(row.workspaceId)
    // The per-person limits such a default gave are named with it.
    else if (row.default.provider_key_id !== null) ownProviderDefaults += 1
  }
  for (const ceiling of ceilings) {
    if (ceiling.budget_id !== budgetId) continue
    const where =
      ceiling.scope_type === "workspace_member"
        ? placementWorkspace.get(ceiling.scope_id)
        : ceiling.scope_type === "workspace"
          ? ceiling.scope_id
          : undefined
    if (where === workspaceId) {
      // This workspace's people are the default's own; its total is another limit.
      if (ceiling.scope_type === "workspace") isOwnTotal = true
      continue
    }
    if (where) others.add(where)
    // A placement off the roster is someone who left: no limit of theirs moves.
    else if (ceiling.scope_type !== "workspace_member") otherLimits += 1
  }
  return {
    workspaces: [...others]
      .map(workspaceName)
      .sort((a, b) => a.localeCompare(b)),
    otherLimits,
    isOwnTotal,
    ownProviderDefaults,
  }
}

export interface SharedBudget {
  workspaces: string[]
  otherLimits: number
  isOwnTotal: boolean
  /** Defaults of this workspace for a single provider key that hold it too. */
  ownProviderDefaults: number
}

export const UNSHARED: SharedBudget = {
  workspaces: [],
  otherLimits: 0,
  isOwnTotal: false,
  ownProviderDefaults: 0,
}

export function isBudgetShared(sharing: SharedBudget): boolean {
  return sharedCount(sharing) > 0
}

function sharedCount({
  workspaces,
  otherLimits,
  isOwnTotal,
  ownProviderDefaults,
}: SharedBudget): number {
  return (
    workspaces.length + otherLimits + (isOwnTotal ? 1 : 0) + ownProviderDefaults
  )
}

/** What saving also changes, or "" when the budget is this workspace's alone. */
export function sharedBudgetWords(
  sharing: SharedBudget,
  workspace: string,
): string {
  const { workspaces, otherLimits, isOwnTotal, ownProviderDefaults } = sharing
  const lead = (said: boolean, first: string, next: string) =>
    said ? next : first
  const parts: string[] = []
  if (isOwnTotal) {
    parts.push(
      `This budget is also ${workspace}’s limit for the whole workspace.`,
    )
  }
  if (ownProviderDefaults > 0) {
    parts.push(
      `${lead(parts.length > 0, "This budget is also", "It is also")} ${workspace}’s default limit for ${
        ownProviderDefaults === 1
          ? "one provider key"
          : `${ownProviderDefaults} provider keys`
      }.`,
    )
  }
  if (workspaces.length > 0) {
    parts.push(
      `${lead(parts.length > 0, "This budget is also", "It is also")} the limit in ${listNames(workspaces)}.`,
    )
  }
  if (otherLimits > 0) {
    parts.push(
      `${lead(parts.length > 0, "This budget also sets", "It also sets")} ${
        otherLimits === 1 ? "1 other limit" : `${otherLimits} other limits`
      }, on an API key or across the organization.`,
    )
  }
  const count = sharedCount(sharing)
  return parts.length > 0
    ? `${parts.join(" ")} Saving changes ${count === 1 ? "that limit" : "those limits"} too.`
    : ""
}
