import { useState } from "react"

import type { TaskBudget } from "@/client"
import { ConfirmButton } from "@/design-system/actions/ConfirmButton"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { Field } from "@/design-system/forms/Field"
import { type ReceiptTask, useSetTaskBudget } from "@/shared/api/receipts"
import { formatSpend } from "@/shared/helpers/format"

// The server keeps a budget to the micro-dollar.
const AMOUNT = /^\d+(\.\d{1,6})?$/

function about(budget: TaskBudget): string | undefined {
  if (budget.source === "set") {
    return budget.suggested_usd === null
      ? undefined
      : `Your other branches here suggest ${formatSpend(budget.suggested_usd)}.`
  }
  if (budget.source === "history" && budget.limit_usd !== null) {
    return `No budget is set, so ${formatSpend(budget.limit_usd)} is used: three of four of your ${budget.history_tasks} other branches here cost less.`
  }
  return "No budget is set. Your agent is told one once five of your other branches here have a cost, or when you set one."
}

/** What the row menu says about the budget now, under its label. */
export function taskBudgetHint(budget: TaskBudget): string {
  if (budget.limit_usd === null) return "None is set"
  return budget.source === "set"
    ? `${formatSpend(budget.limit_usd)} now`
    : `${formatSpend(budget.limit_usd)} now, from your other branches`
}

/**
 * Set or remove the signed-in person's own budget for one branch. The budget
 * is advice their agent is told; no request is refused for it.
 */
export function TaskBudgetDialog({
  task,
  budget,
  workspaceId,
  onClose,
}: {
  task: ReceiptTask
  budget: TaskBudget
  workspaceId?: string
  onClose: () => void
}) {
  const save = useSetTaskBudget(workspaceId)
  const isSet = budget.source === "set"
  const initial =
    isSet && budget.limit_usd !== null ? String(budget.limit_usd) : ""
  const [text, setText] = useState(initial)
  const amount = text.trim().replace(/^\$/, "")
  const isAmount =
    AMOUNT.test(amount) && Number.isFinite(Number(amount)) && Number(amount) > 0

  return (
    <FormDialog
      isOpen
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={`Budget for ${task.branch}`}
      description="Your agent sees this budget and asks before it goes past. No request is blocked."
      submitLabel="Save budget"
      isPending={save.isPending}
      error={save.error}
      isDirty={text !== initial}
      isSubmitDisabled={!isAmount}
      onSubmit={() => {
        if (isAmount && !save.isPending)
          save.mutate(
            { ...task, limit_usd: Number(amount) },
            { onSuccess: onClose },
          )
      }}
      footerStart={
        isSet ? (
          <ConfirmButton
            confirmLabel="Remove budget"
            isPending={save.isPending}
            onConfirm={() =>
              save.mutate({ ...task, limit_usd: null }, { onSuccess: onClose })
            }
          >
            Remove budget
          </ConfirmButton>
        ) : undefined
      }
    >
      <Field
        label="Budget in USD"
        value={text}
        onChange={setText}
        placeholder="0.00"
        inputMode="decimal"
        description={about(budget)}
        isInvalid={amount !== "" && !isAmount}
        errorMessage="Enter an amount above 0, such as 3 or 2.50."
        isDisabled={save.isPending}
        autoFocus
      />
    </FormDialog>
  )
}
