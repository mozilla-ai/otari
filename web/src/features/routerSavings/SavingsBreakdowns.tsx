import { useState } from "react"
import type { SavingsByAgentType, SavingsBySwap } from "@/client"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { useIsMobile } from "@/design-system/hooks/useIsMobile"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import {
  basisOf,
  formatSaved,
  formatSavedRate,
  isKeptModel,
  isLoss,
  pricedCount,
  savedFraction,
  spentOn,
  swapNames,
} from "@/features/routerSavings/savingsModel"
import { formatNumber, formatSpend } from "@/shared/helpers/format"

const money = (value: number) => (
  <span className="text-mono-caption text-foreground">
    {formatSpend(value)}
  </span>
)

/** A group's two costs, its saving and its rate, or that it has no price to show. */
function moneyColumns<Row extends SavingsByAgentType | SavingsBySwap>(
  rows: Row[],
  isMobile: boolean,
): DataTableColumn<Row>[] {
  // A row with no price says why once, in its first money cell.
  const priced = (row: Row, value: number) =>
    pricedCount(row) > 0 ? money(value) : null
  // Every row saying the same thing is a column that repeats the tile above it,
  // so the basis earns its lane only where a reader has to tell two apart.
  const bases = new Set(rows.filter((row) => pricedCount(row) > 0).map(basisOf))
  return [
    {
      id: "baseline",
      header: "Would have spent",
      align: "end",
      cell: (row) =>
        priced(row, row.baseline_cost) ?? (
          <span className="text-caption">{basisOf(row)}</span>
        ),
    },
    {
      id: "spent",
      header: "Spent",
      align: "end",
      cell: (row) => priced(row, spentOn(row)),
    },
    {
      id: "saved",
      header: "Saved",
      align: "end",
      cell: (row) =>
        pricedCount(row) > 0 ? (
          <span
            className={`text-mono-caption ${isLoss(row.net_saved) ? "text-danger" : "text-foreground"}`}
          >
            {formatSaved(row.net_saved)}
          </span>
        ) : null,
    },
    {
      id: "rate",
      header: "Saved %",
      align: "end",
      cell: (row) => {
        const fraction = savedFraction(row)
        if (fraction === null) return null
        return (
          <span
            className={`text-mono-caption ${isLoss(row.net_saved) ? "text-danger" : "text-foreground"}`}
          >
            {formatSavedRate(fraction)}
          </span>
        )
      },
    },
    ...(!isMobile && bases.size > 1
      ? ([
          {
            id: "basis",
            header: "Basis",
            cell: (row) =>
              pricedCount(row) > 0 ? (
                <span className="text-caption">{basisOf(row)}</span>
              ) : null,
          },
        ] satisfies DataTableColumn<Row>[])
      : []),
  ]
}

const subagents = (count: number) =>
  `${formatNumber(count)} ${count === 1 ? "subagent" : "subagents"}`

/** What each subagent type saved, largest saving first. */
function AgentTypeTable({
  rows,
  windowWords,
}: {
  rows: SavingsByAgentType[]
  /** The period in words, for the empty table. */
  windowWords: string
}) {
  const isMobile = useIsMobile()
  const columns: DataTableColumn<SavingsByAgentType>[] = [
    {
      id: "agent",
      header: "Subagent type",
      isRowHeader: true,
      cell: (row) => (
        <span className="flex min-w-0 flex-col">
          <span className="truncate text-foreground">{row.agent_type}</span>
          <span className="truncate text-caption">
            {formatNumber(row.decisions)}{" "}
            {row.decisions === 1 ? "recommendation" : "recommendations"}
          </span>
        </span>
      ),
    },
    ...moneyColumns(rows, isMobile),
  ]
  return (
    <TableScrollFrame className="flex flex-col gap-2">
      <DataTable
        ariaLabel="Savings by subagent type"
        columns={columns}
        rows={rows}
        getRowKey={(row) => row.agent_type}
        emptyContent={
          <EmptyMessage>
            No subagent type has reported what it consumed {windowWords}.
          </EmptyMessage>
        }
        mobileLayout="cards"
      />
    </TableScrollFrame>
  )
}

/** What each switch of a baseline model for the model run on saved. */
function SwitchTable({
  rows,
  windowWords,
}: {
  rows: SavingsBySwap[]
  /** The period in words, for the empty table. */
  windowWords: string
}) {
  const isMobile = useIsMobile()
  const columns: DataTableColumn<SavingsBySwap>[] = [
    {
      id: "swap",
      header: "Ran on",
      isRowHeader: true,
      cell: (row) => {
        const names = swapNames(row)
        return (
          <span className="flex min-w-0 flex-col">
            <span className="text-mono-caption text-foreground [overflow-wrap:anywhere]">
              {names.ranOn}
            </span>
            <span className="text-caption [overflow-wrap:anywhere]">
              instead of {names.baseline} · {subagents(row.decisions)}
            </span>
          </span>
        )
      },
    },
    ...moneyColumns(rows, isMobile),
  ]
  return (
    <TableScrollFrame className="flex flex-col gap-2">
      <DataTable
        ariaLabel="Savings by model switch"
        columns={columns}
        rows={rows}
        getRowKey={(row) => `${row.baseline_model} ${row.ran_on}`}
        emptyContent={
          <EmptyMessage>No subagent switched model {windowWords}.</EmptyMessage>
        }
        mobileLayout="cards"
      />
    </TableScrollFrame>
  )
}

const TABS = [
  { id: "agent", label: "By subagent type" },
  { id: "switch", label: "By model switch" },
] as const

type BreakdownTab = (typeof TABS)[number]["id"]

/**
 * The two breakdowns of what the router saved, as one set of tabs: a subagent
 * type that saved a lot and a swap that saved a lot are different questions, so
 * they are different views rather than two tables stacked. The switches leave
 * out the subagents that ran on the model they would have started on, whose
 * change is inside them rather than a change of model.
 */
export function SavingsBreakdowns({
  byAgentType,
  bySwap,
  windowWords,
}: {
  byAgentType: SavingsByAgentType[]
  bySwap: SavingsBySwap[]
  /** The period in words, for the empty tables. */
  windowWords: string
}) {
  const [tab, setTab] = useState<BreakdownTab>("agent")
  const switched = bySwap.filter((row) => !isKeptModel(row))
  return (
    <section aria-label="Breakdown" className="flex flex-col gap-4">
      <TabRow>
        {TABS.map((entry) => (
          <Tab
            key={entry.id}
            isActive={tab === entry.id}
            onPress={() => setTab(entry.id)}
          >
            {entry.label}
          </Tab>
        ))}
      </TabRow>
      {tab === "agent" ? (
        <AgentTypeTable rows={byAgentType} windowWords={windowWords} />
      ) : (
        <SwitchTable rows={switched} windowWords={windowWords} />
      )}
    </section>
  )
}
