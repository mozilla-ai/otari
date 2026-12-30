import {
  budgetSharedWith,
  isBudgetShared,
  sharedBudgetWords,
  UNSHARED,
} from "@/features/spend/sharedBudget"
import { useAllSpendCeilings } from "@/shared/api/budgets"
import { useOrganizationMembers } from "@/shared/api/organizations"
import {
  useAllWorkspaceBudgetDefaults,
  useWorkspaces,
} from "@/shared/api/workspaces"

const NO_IDS: string[] = []

export interface BudgetSharing {
  /** What saving also changes, or "" when the budget is this workspace's alone. */
  words: string
  isShared: boolean
  /** A read that says what else changes failed. */
  isUnread: boolean
  /** The reads have not all answered yet. */
  isLoading: boolean
}

/**
 * What else a workspace's per-person default budget limits. Nothing is said to
 * be shared until every read has answered, so a dialog waits for `isLoading`.
 */
export function useBudgetSharing({
  budgetId,
  workspaceId,
  workspace,
  enabled,
}: {
  budgetId: string | null
  /** The workspace being changed, whose own limits on the budget are named apart. */
  workspaceId: string | null
  /** Its name, as the sentence says it. */
  workspace: string
  enabled: boolean
}): BudgetSharing {
  const allWorkspaces = useWorkspaces(enabled)
  const allDefaults = useAllWorkspaceBudgetDefaults(
    enabled ? (allWorkspaces.data ?? []).map((one) => one.id) : NO_IDS,
  )
  const ceilings = useAllSpendCeilings(enabled)
  const members = useOrganizationMembers(enabled)

  const reads = [allWorkspaces, ceilings, members]
  const isUnread =
    reads.some((read) => read.isError) || allDefaults.error !== null
  const isLoading =
    reads.some((read) => read.data === undefined) || !allDefaults.isSuccess
  const sharing =
    budgetId && workspaceId && !isUnread && !isLoading
      ? budgetSharedWith({
          budgetId,
          workspaceId,
          defaults: allDefaults.data,
          ceilings: ceilings.data ?? [],
          members: members.data ?? [],
          workspaceName: (id) =>
            allWorkspaces.data?.find((one) => one.id === id)?.name ??
            members.data
              ?.flatMap((member) => member.workspaces ?? [])
              .find((place) => place.workspace_id === id)?.workspace_name ??
            "another workspace",
        })
      : UNSHARED
  return {
    words: sharedBudgetWords(sharing, workspace),
    isShared: isBudgetShared(sharing),
    isUnread,
    isLoading,
  }
}
