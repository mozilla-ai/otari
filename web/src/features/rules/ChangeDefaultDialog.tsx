import { useState } from "react"
import type { TeamDefault } from "@/features/rules/rules"
import { LimitDialog } from "@/features/spend/LimitDialog"
import {
  DEFAULT_LIMIT_DESCRIPTION,
  defaultLimitTitle,
} from "@/features/spend/limitCopy"
import { useBudgetSharing } from "@/features/spend/useBudgetSharing"
import { useUpdateOrganizationBudget } from "@/shared/api/budgets"

/**
 * A workspace's per-person default, by its amount: the budget it points at,
 * as `WorkspaceDefaultLimit` changes it. Owners and admins only.
 */
export function ChangeDefaultDialog({
  teamDefault,
  onClose,
}: {
  teamDefault: TeamDefault
  onClose: () => void
}) {
  const updateBudget = useUpdateOrganizationBudget()
  const [error, setError] = useState<unknown>()
  const {
    words: sharingWords,
    isShared,
    isUnread,
    isLoading,
  } = useBudgetSharing({
    budgetId: teamDefault.budgetId,
    workspaceId: teamDefault.workspaceId,
    workspace: teamDefault.team,
    enabled: true,
  })
  return (
    <LimitDialog
      isOpen
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={defaultLimitTitle(teamDefault.team)}
      description={DEFAULT_LIMIT_DESCRIPTION}
      initial={teamDefault.max !== null ? String(teamDefault.max) : ""}
      period={teamDefault.period}
      isPending={updateBudget.isPending}
      error={error}
      notice={
        isUnread
          ? "Otari could not check whether other workspaces or limits use this budget. Saving changes every limit that does."
          : sharingWords
      }
      submitLabel={isShared ? "Update shared budget" : "Save limit"}
      isSubmitBlocked={isLoading && !isUnread}
      onSave={(amount) => {
        setError(undefined)
        updateBudget
          .mutateAsync({
            id: teamDefault.budgetId,
            body: { max_budget: amount },
          })
          .then(onClose, setError)
      }}
    />
  )
}
