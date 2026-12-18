import type {
  OrganizationMember,
  OrganizationSpendCeiling,
  WorkspaceBudgetDefault,
} from "@/client"
import { listNames } from "@/features/organization/roles"

/**
 * Where else a workspace's default budget sets a limit: the other workspaces
 * that hand it out or cap someone with it, and any limit outside a workspace.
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
}): { workspaces: string[]; otherLimits: number } {
  const placementWorkspace = new Map<string, string>()
  for (const member of members) {
    for (const place of member.workspaces ?? []) {
      placementWorkspace.set(place.workspace_member_id, place.workspace_id)
    }
  }
  const others = new Set<string>()
  let otherLimits = 0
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
    if (where === workspaceId) continue
    if (where) others.add(where)
    // A placement off the roster is someone who left: no limit of theirs moves.
    else if (ceiling.scope_type !== "workspace_member") otherLimits += 1
  }
  return {
    workspaces: [...others]
      .map(workspaceName)
      .sort((a, b) => a.localeCompare(b)),
    otherLimits,
  }
}

/** What saving also changes, or "" when the budget is this workspace's alone. */
export function sharedBudgetWords({
  workspaces,
  otherLimits,
}: {
  workspaces: readonly string[]
  otherLimits: number
}): string {
  const parts = [
    workspaces.length > 0
      ? `This budget is also the limit in ${listNames(workspaces)}.`
      : "",
    otherLimits > 0
      ? `${workspaces.length > 0 ? "It also sets" : "This budget also sets"} ${
          otherLimits === 1 ? "1 other limit" : `${otherLimits} other limits`
        } outside a workspace.`
      : "",
  ].filter(Boolean)
  return parts.length > 0
    ? `${parts.join(" ")} Saving changes ${
        workspaces.length + otherLimits === 1 ? "that limit" : "those limits"
      } too.`
    : ""
}
