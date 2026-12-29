import { Button } from "@heroui/react"
import { useMemo, useState } from "react"
import { FiEdit2 } from "react-icons/fi"

import type { Receipt } from "@/client"
import { RowMenu, RowMenuPlaceholder } from "@/design-system/actions/RowMenu"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { ReceiptDetailPanel } from "@/features/receipts/ReceiptDetailPanel"
import { ReceiptsSetup } from "@/features/receipts/ReceiptsSetup"
import { TaskBudgetCell } from "@/features/receipts/TaskBudgetCell"
import {
  TaskBudgetDialog,
  taskBudgetHint,
} from "@/features/receipts/TaskBudgetDialog"
import { useOrganizationContext } from "@/shared/api/organizations"
import { type ReceiptFilters, useReceipts } from "@/shared/api/receipts"
import {
  formatNumber,
  formatRelative,
  formatSpend,
} from "@/shared/helpers/format"

// A branch name can hold any character a repository name can, so the key is the pair as JSON.
const keyOf = (row: Receipt) => JSON.stringify([row.repo, row.branch])

const COLUMNS: DataTableColumn<Receipt>[] = [
  {
    id: "branch",
    header: "Task",
    isRowHeader: true,
    cell: (row) => (
      <span className="flex min-w-0 flex-col">
        <span className="text-mono-caption text-foreground [overflow-wrap:anywhere]">
          {row.branch}
        </span>
        <span className="text-caption [overflow-wrap:anywhere]">
          {row.repo}
        </span>
      </span>
    ),
  },
  {
    id: "cost",
    header: "Spent",
    align: "end",
    cell: (row) => (
      <span className="text-mono-caption text-foreground">
        {formatSpend(row.cost)}
      </span>
    ),
  },
  {
    id: "sessions",
    header: "Sessions",
    align: "end",
    cell: (row) => formatNumber(row.sessions),
  },
  {
    id: "requests",
    header: "Requests",
    align: "end",
    cell: (row) => formatNumber(row.requests),
  },
  {
    id: "last",
    header: "Last activity",
    align: "end",
    cell: (row) => formatRelative(row.last_activity),
  },
]

// The signed-in person's own budget, also on a row that counts other people's spend.
const BUDGET_COLUMN: DataTableColumn<Receipt> = {
  id: "budget",
  header: "Your budget",
  align: "end",
  cell: (row) => <TaskBudgetCell budget={row.budget ?? null} />,
}

// The budget sits beside what it is compared with: after "Spent".
const DATA_COLUMNS = [
  ...COLUMNS.slice(0, 2),
  BUDGET_COLUMN,
  ...COLUMNS.slice(2),
]

/**
 * Spend by task, where a task is one Git branch of one repository: the usage of
 * the agent sessions that reported working on it. The server decides whose
 * sessions the caller reads, within the filters. A row opens the branch's cost
 * by model and by session under it. A task the signed-in person worked on also
 * shows their own budget for it.
 */
export function ReceiptsBreakdown({
  filters,
  windowWords,
  isEnabled = true,
}: {
  filters: ReceiptFilters
  /** The period in words, for the empty state. */
  windowWords: string
  /** False while a filter the read needs is still unknown. */
  isEnabled?: boolean
}) {
  const receipts = useReceipts(filters, isEnabled)
  const organizationId = useOrganizationContext().data?.organization?.id
  const [openKey, setOpenKey] = useState<string | null>(null)
  // The workspace is the one the row was read in, so a later change of
  // selection cannot move an open dialog's save to another workspace. The
  // organization cannot be pinned that way: a save goes to the session's
  // active one, so a dialog whose organization is left is closed instead.
  const [budgeting, setBudgeting] = useState<{
    row: Receipt
    workspaceId: string | undefined
    organizationId: string | undefined
  } | null>(null)
  if (budgeting && budgeting.organizationId !== organizationId) {
    setBudgeting(null)
  }
  // Rows of the period or scope just left, kept while the new answer loads.
  const isUpdating = receipts.isPlaceholderData

  const columns = useMemo<DataTableColumn<Receipt>[]>(
    () => [
      ...DATA_COLUMNS,
      {
        id: "actions",
        // The menu names its row, so the header is for screen readers.
        header: <span className="sr-only">Actions</span>,
        align: "end",
        placeholder: <RowMenuPlaceholder />,
        cell: (row) => {
          const budget = row.budget
          if (!budget) return null
          return (
            <RowMenu
              label={`Actions for ${row.branch}`}
              actions={[
                {
                  id: "budget",
                  label:
                    budget.source === "set" ? "Change budget…" : "Set budget…",
                  // A kept row's budget is the last scope's, and a save would
                  // write it to the new one.
                  hint: isUpdating
                    ? "Wait until these tasks update"
                    : taskBudgetHint(budget),
                  isDisabled: isUpdating,
                  icon: FiEdit2,
                  run: () =>
                    setBudgeting({
                      row,
                      workspaceId: filters.workspace_id,
                      organizationId,
                    }),
                },
              ]}
            />
          )
        },
      },
    ],
    [isUpdating, filters.workspace_id, organizationId],
  )

  const rows = receipts.data?.pages.flatMap((page) => page.items)
  // Mounted whatever the list shows, so a list that empties or fails under an
  // open dialog does not drop its draft or the outcome of its save.
  const dialog = budgeting?.row.budget ? (
    <TaskBudgetDialog
      key={keyOf(budgeting.row)}
      task={{ repo: budgeting.row.repo, branch: budgeting.row.branch }}
      budget={budgeting.row.budget}
      workspaceId={budgeting.workspaceId}
      onClose={() => setBudgeting(null)}
    />
  ) : null

  if (receipts.isError && !receipts.data) {
    return (
      <>
        <ErrorBanner error={receipts.error} />
        {dialog}
      </>
    )
  }
  if (rows?.length === 0) {
    return (
      <>
        <ReceiptsSetup window={windowWords} />
        {dialog}
      </>
    )
  }
  return (
    <>
      <TableScrollFrame
        className={`otari-breakdown flex flex-col gap-2 ${isUpdating ? "opacity-60" : ""}`}
      >
        <DataTable
          ariaLabel="Spend by task"
          columns={columns}
          rows={rows ?? []}
          getRowKey={keyOf}
          isLoading={!rows}
          // A row kept from the last selection opens nothing: its detail would answer the new one.
          onRowAction={(key) => {
            if (!isUpdating) setOpenKey(key === openKey ? null : key)
          }}
          detailKey={isUpdating ? null : openKey}
          renderDetail={(row) => (
            <ReceiptDetailPanel
              task={{ repo: row.repo, branch: row.branch }}
              filters={filters}
            />
          )}
          mobileLayout="cards"
        />
      </TableScrollFrame>
      {isUpdating ? (
        <p role="status" className="text-sm text-muted">
          Updating. These tasks are from the last selection.
        </p>
      ) : null}
      {receipts.isError && receipts.data ? (
        <ErrorBanner error={receipts.error} />
      ) : null}
      {receipts.hasNextPage && !isUpdating ? (
        <Button
          variant="ghost"
          className="min-h-11 self-start md:min-h-9"
          onPress={() => void receipts.fetchNextPage()}
          isDisabled={receipts.isFetchingNextPage}
        >
          Show more tasks
        </Button>
      ) : null}
      {dialog}
      <p className="text-sm text-muted">
        A task is one Git branch. Only requests inside a session that reported
        its branch are counted, so tasks can add up to less than the spend
        above. A row opens its models and sessions. Your budget counts all that
        you spent on the branch, so it can differ from the row's spend.
      </p>
    </>
  )
}
