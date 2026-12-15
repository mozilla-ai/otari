import type { TaskBudget } from "@/client"
import { formatSpend } from "@/shared/helpers/format"

/**
 * A task's budget in its row: how much of it is spent, as a bar and as figures.
 * The spend is the budget's own, counted as far back as reports are kept, so it
 * can be more than the row's cost in the period.
 */
export function TaskBudgetCell({ budget }: { budget: TaskBudget | null }) {
  const limit = budget?.limit_usd
  if (!budget || limit === null || limit === undefined) {
    return <span className="text-muted">—</span>
  }
  const share = limit > 0 ? budget.spent_usd / limit : 1
  const isSpent = share >= 1
  return (
    <span className="flex flex-col items-end gap-1">
      <span className="text-mono-caption text-foreground">
        {formatSpend(budget.spent_usd)} of {formatSpend(limit)}
        {budget.source === "history" ? (
          <span className="text-muted"> auto</span>
        ) : null}
      </span>
      <span className="block h-[0.1875rem] w-[6.25rem] shrink-0 bg-surface-subtle">
        <span
          className={`block h-full ${isSpent ? "bg-danger" : "bg-accent"}`}
          style={{ width: `${Math.min(100, share * 100)}%` }}
        />
      </span>
      {isSpent ? <span className="sr-only">The budget is spent.</span> : null}
    </span>
  )
}
