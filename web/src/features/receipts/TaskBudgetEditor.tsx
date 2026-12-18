import { useState } from "react"

import type { TaskBudget } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Field } from "@/design-system/forms/Field"
import { type ReceiptTask, useSetTaskBudget } from "@/shared/api/receipts"
import { formatSpend } from "@/shared/helpers/format"

const AMOUNT = /^\d+(\.\d{1,2})?$/

function about(budget: TaskBudget): string {
  if (budget.source === "set") {
    return budget.suggested_usd === null
      ? "You set this budget."
      : `You set this budget. Your other branches here suggest ${formatSpend(budget.suggested_usd)}.`
  }
  if (budget.source === "history" && budget.limit_usd !== null) {
    return `No budget is set, so ${formatSpend(budget.limit_usd)} is used: three of four of your ${budget.history_tasks} other branches here cost less.`
  }
  return "No budget is set. Your agent is told one once five of your other branches here have a cost, or when you set one."
}

/**
 * Set or remove the signed-in person's own budget for one branch. The budget
 * is advice their agent is told; no request is refused for it.
 */
export function TaskBudgetEditor({
  task,
  budget,
  workspaceId,
}: {
  task: ReceiptTask
  budget: TaskBudget
  workspaceId?: string
}) {
  const save = useSetTaskBudget(workspaceId)
  const isSet = budget.source === "set"
  const [text, setText] = useState(
    isSet && budget.limit_usd !== null ? String(budget.limit_usd) : "",
  )
  const amount = text.trim().replace(/^\$/, "")
  const isAmount =
    AMOUNT.test(amount) && Number.isFinite(Number(amount)) && Number(amount) > 0
  const isInvalid = amount !== "" && !isAmount

  return (
    <section
      aria-label="Your task budget"
      className="flex min-w-0 flex-col gap-2 lg:col-span-2"
    >
      <h3 className="text-title">Your task budget</h3>
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(event) => {
          event.preventDefault()
          if (isAmount && !save.isPending)
            save.mutate({ ...task, limit_usd: Number(amount) })
        }}
      >
        <Field
          label="Budget in USD"
          value={text}
          onChange={setText}
          placeholder="0.00"
          inputMode="decimal"
          isInvalid={isInvalid}
          errorMessage="Enter an amount above 0, such as 3 or 2.50."
        />
        <Button
          type="submit"
          variant="primary"
          isPending={save.isPending}
          isDisabled={!isAmount}
        >
          Save
        </Button>
        {isSet ? (
          <Button
            isDisabled={save.isPending}
            onPress={() =>
              save.mutate(
                { ...task, limit_usd: null },
                {
                  // An amount typed while the removal was on its way is newer than the removal.
                  onSuccess: () => setText((now) => (now === text ? "" : now)),
                },
              )
            }
          >
            Remove
          </Button>
        ) : null}
      </form>
      <p className="text-sm text-muted">
        {about(budget)} Your coding agent is told the budget and asks before it
        goes past. No request is refused for it.
      </p>
      {save.isError ? <ErrorBanner error={save.error} /> : null}
    </section>
  )
}
