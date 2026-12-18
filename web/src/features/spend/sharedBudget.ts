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
}): { workspaces: string[]; otherLimits: number; isOwnTotal: boolean } {
  const placementWorkspace = new Map<string, string>()
  for (const member of members) {
    for (const place of member.workspaces ?? []) {
      placementWorkspace.set(place.workspace_member_id, place.workspace_id)
    }
  }
  const others = new Set<string>()
  let otherLimits = 0
  let isOwnTotal = false
  for (const row of defaults) {
    if (row.default.budget_id === budgetId && row.workspaceId !== workspaceId) {
      others.add(row.workspaceId)
    }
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
  }
}

/** What saving also changes, or "" when the budget is this workspace's alone. */
export function sharedBudgetWords(
  {
    workspaces,
    otherLimits,
    isOwnTotal,
  }: {
    workspaces: readonly string[]
    otherLimits: number
    isOwnTotal: boolean
  },
  workspace: string,
): string {
  const lead = (said: boolean, first: string, next: string) =>
    said ? next : first
  const parts: string[] = []
  if (isOwnTotal) {
    parts.push(
      `This budget is also ${workspace}’s limit for the whole workspace.`,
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
  const count = workspaces.length + otherLimits + (isOwnTotal ? 1 : 0)
  return parts.length > 0
    ? `${parts.join(" ")} Saving changes ${count === 1 ? "that limit" : "those limits"} too.`
    : ""
}
