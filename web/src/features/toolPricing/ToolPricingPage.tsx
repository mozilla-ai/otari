import { useState } from "react"
import { FiEdit2 } from "react-icons/fi"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { usePricesInEffect } from "@/shared/api/pricing"
import { useSettings } from "@/shared/api/settings"
import { formatDateTimeMinutes } from "@/shared/helpers/format"

import { ToolRateCell } from "./ToolRateCell"
import { ToolRateForm } from "./ToolRateForm"
import {
  GATEWAY_ROWS,
  hasUnpricedRow,
  type PricedRow,
  pairWithRates,
  type ToolPricingService,
  toPerCall,
  toRowId,
} from "./toolRates"

// What the deployment charges for each call of code execution.
// Deployment-scoped: one price list for every organization, which an
// organization's own override can still narrow.
//
// Operator-only. `/pricing` refuses everyone else with a 403, so the rail shows
// the row and the page words the refusal itself rather than rendering a table
// of errors.

const TITLES: Readonly<Record<ToolPricingService, string>> = {
  code_execution: "Code execution pricing",
}

export function ToolPricingPage({ service }: { service: ToolPricingService }) {
  const { isOperator, isSettled } = useDeploymentOperator()
  const settings = useSettings(isOperator)
  const [editingId, setEditingId] = useState("")

  const rows = GATEWAY_ROWS[service]
  const prices = usePricesInEffect(rows, isOperator)

  if (!isSettled) {
    return <PageLoading label={`Loading ${TITLES[service].toLowerCase()}…`} />
  }
  if (!isOperator) {
    return (
      <PageStack>
        <PageIntro title={TITLES[service]} />
        <EmptyState
          title={`${TITLES[service]} is not available to you`}
          description="Setting what this deployment charges for its tools is for its operators. Ask one of them if you need access here."
        />
      </PageStack>
    )
  }

  const entries = pairWithRates(rows, prices)
  // The require_pricing banner sits above the table, so the table waits until
  // it is known whether the banner shows: the setting, and when it is on, the
  // rates that decide whether any row is unpriced.
  const isBannerKnown =
    !settings.isPending &&
    (settings.data?.require_pricing !== true ||
      entries.every(({ price }) => !price.isPending))
  const editing = entries.find((entry) => toRowId(entry.row) === editingId)

  const columns: DataTableColumn<PricedRow>[] = [
    {
      id: "tool",
      header: "Tool",
      isRowHeader: true,
      cell: ({ row }) => (
        <span className="flex flex-col gap-0.5">
          <span className="font-medium text-foreground">{row.label}</span>
          <span className="text-caption">{row.role}</span>
        </span>
      ),
    },
    {
      id: "key",
      header: "Priced under",
      cell: ({ row }) => (
        <code className="font-mono text-caption">{row.modelKey}</code>
      ),
    },
    {
      id: "price",
      header: "Price per call",
      cell: (entry) => <ToolRateCell entry={entry} />,
    },
    {
      id: "since",
      header: "Since",
      cell: ({ price }) => (
        <span className="text-muted">
          {formatDateTimeMinutes(price.data?.effective_at)}
        </span>
      ),
    },
    {
      id: "actions",
      header: "Actions",
      align: "end",
      cell: (entry) => (
        <RowActionRow>
          <RowAction
            icon={FiEdit2}
            label="Edit…"
            ariaLabel={`Edit the price of ${entry.row.label}`}
            // An unread rate would be overwritten by a price nobody saw.
            isDisabled={entry.price.isPending || entry.price.isError}
            onPress={() => setEditingId(toRowId(entry.row))}
          />
        </RowActionRow>
      ),
    },
  ]

  return (
    <PageStack>
      <PageIntro title={TITLES[service]} />

      {!isBannerKnown ? (
        <PageLoading label={`Loading ${TITLES[service].toLowerCase()}…`} />
      ) : null}

      {isBannerKnown &&
      hasUnpricedRow(entries) &&
      settings.data?.require_pricing === true ? (
        <InfoBanner tone="warning">
          require_pricing is on, so a request that would run an unpriced tool is
          refused with 402 before the model is called. A rate of 0 prices a tool
          as free.
        </InfoBanner>
      ) : null}

      {isBannerKnown ? (
        <DataTable
          ariaLabel={TITLES[service]}
          columns={columns}
          rows={entries}
          getRowKey={(entry) => toRowId(entry.row)}
          mobileLayout="cards"
        />
      ) : null}

      {editing ? (
        <ToolRateForm
          key={editingId}
          row={editing.row}
          current={
            editing.price.data
              ? toPerCall(editing.price.data.input_price_per_million)
              : undefined
          }
          onClose={() => setEditingId("")}
        />
      ) : null}
    </PageStack>
  )
}
