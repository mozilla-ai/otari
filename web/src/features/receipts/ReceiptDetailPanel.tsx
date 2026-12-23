import { Link } from "@tanstack/react-router"

import type { ReceiptModel, ReceiptSession } from "@/client"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import {
  type ReceiptFilters,
  type ReceiptTask,
  useReceiptDetail,
} from "@/shared/api/receipts"
import {
  formatDateTimeMinutes,
  formatNumber,
  formatSpend,
} from "@/shared/helpers/format"
import { useSurfaces } from "@/shared/hooks/useDeployment"

// The server's caps on the detail (`_BREAKDOWN_TOP_N` and `_RECEIPT_SESSIONS` in
// usage_and_telemetry/_service.py). The branch total counts every session.
const MODEL_CAP = 100
const SESSION_CAP = 200

const money = (value: number) => (
  <span className="text-mono-caption text-foreground">
    {formatSpend(value)}
  </span>
)

/** One branch's cost by model and by session, opened under its row. */
export function ReceiptDetailPanel({
  task,
  filters,
}: {
  task: ReceiptTask
  filters: ReceiptFilters
}) {
  const detail = useReceiptDetail(task, filters)
  const surfaces = useSurfaces()
  const hasTraces = surfaces("traces")
  const hasModels = surfaces("models")
  if (detail.isPending) return <PageLoading />
  if (!detail.data) return <ErrorBanner error={detail.error} />

  const modelColumns: DataTableColumn<ReceiptModel>[] = [
    {
      id: "model",
      header: "Model",
      isRowHeader: true,
      // The name is what the agent sent, not a catalog id, so it opens the
      // catalog searched for it rather than a model page.
      cell: (row) =>
        hasModels ? (
          <Link
            to="/models"
            search={{ q: row.model }}
            aria-label={`Find ${row.model} in Models`}
            className="text-mono-caption text-link underline [overflow-wrap:anywhere] pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center"
          >
            {row.model}
          </Link>
        ) : (
          <span className="text-mono-caption text-foreground [overflow-wrap:anywhere]">
            {row.model}
          </span>
        ),
    },
    {
      id: "requests",
      header: "Requests",
      align: "end",
      cell: (row) => formatNumber(row.requests),
    },
    {
      id: "cost",
      header: "Cost",
      align: "end",
      cell: (row) => money(row.cost),
    },
  ]

  const sessionColumns: DataTableColumn<ReceiptSession>[] = [
    {
      id: "session",
      header: "Session",
      isRowHeader: true,
      cell: (row) => (
        <span className="flex min-w-0 items-baseline gap-2">
          {/* Receipts outlive trace capture: with it off there is no page to open. */}
          {hasTraces ? (
            <Link
              to="/traces"
              search={{
                start_date: filters.start_date,
                end_date: filters.end_date,
                peek: row.trace_id,
              }}
              aria-label={`Open the ${formatDateTimeMinutes(row.first_activity)} session in Traces`}
              className="shrink-0 text-link underline pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center"
            >
              {formatDateTimeMinutes(row.first_activity)}
            </Link>
          ) : (
            <span className="shrink-0 text-foreground">
              {formatDateTimeMinutes(row.first_activity)}
            </span>
          )}
          {row.user_alias ? (
            <span className="min-w-0 truncate text-muted">
              {row.user_alias}
            </span>
          ) : null}
        </span>
      ),
    },
    {
      id: "requests",
      header: "Requests",
      align: "end",
      cell: (row) => formatNumber(row.requests),
    },
    {
      id: "cost",
      header: "Cost",
      align: "end",
      cell: (row) => money(row.cost),
    },
  ]

  return (
    <div
      className={`otari-receipt-detail otari-bleed grid border-border-subtle lg:grid-cols-2 lg:border-t ${detail.isPlaceholderData ? "opacity-60" : ""}`}
      aria-busy={detail.isPlaceholderData}
    >
      <section
        aria-label="By model"
        className="otari-gutter flex min-w-0 flex-col gap-2 pt-(--air) has-[>p:last-child]:pb-3"
      >
        <h3 className="text-title">By model</h3>
        <DataTable
          ariaLabel={`Cost of ${task.branch} by model`}
          columns={modelColumns}
          rows={detail.data.by_model}
          getRowKey={(row) => row.model}
        />
        {detail.data.by_model.length >= MODEL_CAP ? (
          <p className="text-sm text-muted">
            The {MODEL_CAP} dearest models. The total above counts all of them.
          </p>
        ) : null}
      </section>
      <section
        aria-label="By session"
        className="otari-gutter flex min-w-0 flex-col gap-2 border-t border-border pt-(--air) has-[>p:last-child]:pb-3 lg:border-t-0 lg:border-l"
      >
        <h3 className="text-title">By session</h3>
        <DataTable
          ariaLabel={`Cost of ${task.branch} by session`}
          columns={sessionColumns}
          rows={detail.data.sessions}
          getRowKey={(row) => row.trace_id}
        />
        {detail.data.sessions.length >= SESSION_CAP ? (
          <p className="text-sm text-muted">
            The {SESSION_CAP} most recent sessions. The total above counts all
            of them.
          </p>
        ) : null}
      </section>
    </div>
  )
}
