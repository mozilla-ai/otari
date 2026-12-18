import { Button } from "@heroui/react"
import { useState } from "react"

import type { Receipt } from "@/client"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { ReceiptDetailPanel } from "@/features/receipts/ReceiptDetailPanel"
import { ReceiptsSetup } from "@/features/receipts/ReceiptsSetup"
import { TaskBudgetCell } from "@/features/receipts/TaskBudgetCell"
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
const ALL_COLUMNS = [...COLUMNS.slice(0, 2), BUDGET_COLUMN, ...COLUMNS.slice(2)]

/**
 * Spend by task, where a task is one Git branch of one repository: the usage of
 * the agent sessions that reported working on it. The server decides whose
 * sessions the caller reads, within the filters. A row opens the branch's cost
 * by model and by session under it. A task the signed-in person worked on also
 * shows their own budget for it, which they set in the row's detail.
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
  const [openKey, setOpenKey] = useState<string | null>(null)

  const rows = receipts.data?.pages.flatMap((page) => page.items)
  // Rows of the period or scope just left, kept while the new answer loads.
  const isUpdating = receipts.isPlaceholderData

  if (receipts.isError && !receipts.data) {
    return <ErrorBanner error={receipts.error} />
  }
  if (rows?.length === 0) {
    return <ReceiptsSetup window={windowWords} />
  }
  return (
    <>
      <TableScrollFrame
        className={`otari-breakdown flex flex-col gap-2 ${isUpdating ? "opacity-60" : ""}`}
      >
        <DataTable
          ariaLabel="Spend by task"
          columns={ALL_COLUMNS}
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
              budget={row.budget ?? undefined}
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
      <p className="text-sm text-muted">
        A task is one Git branch. Only requests inside a session that reported
        its branch are counted, so tasks can add up to less than the spend
        above. A row opens its models and sessions. Your budget counts all that
        you spent on the branch, so it can differ from the row's spend.
      </p>
    </>
  )
}
