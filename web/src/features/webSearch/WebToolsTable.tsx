import { useState } from "react"
import {
  FiActivity,
  FiEdit2,
  FiStar,
  FiTrash2,
  FiXCircle,
} from "react-icons/fi"

import type { SearchProviderInfo } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import {
  TablePagination,
  type TablePaginationProps,
} from "@/design-system/data/TablePagination"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { Badge } from "@/design-system/indicators/Badge"
import { Dot } from "@/design-system/indicators/Dot"
import { Section } from "@/design-system/layout/Section"
import { useTestSearchTool } from "@/shared/api/tools"
import { formatUnitRate } from "@/shared/helpers/format"

import {
  BUILTIN_FETCH,
  describeOptions,
  type ListedWebTool,
  NO_PAGES,
  NO_PAGES_LABEL,
  ORGANIZATION_KEY_ROW,
  TEST_INPUT,
  type ToolPrice,
  testOutcome,
  type WebToolKind,
  type WebToolRow,
} from "./webTools"

// One kind's tools as a table, each beside its price, and as the last row the
// kind's rate for a call on an organization's own key, which no tool prices.
// Clicking a row opens its details in a band under it; the actions stay on the
// row.

/** A tool's row, or the organization keys' rate. */
export type WebToolTableRow =
  | { type: "tool"; tool: ListedWebTool; price: ToolPrice }
  | { type: "organization"; price: ToolPrice }

const COPY: Readonly<
  Record<
    WebToolKind,
    { title: string; add: string; description: string; empty: string }
  >
> = {
  search: {
    title: "Search tools",
    add: "Add search tool",
    description:
      "What the model's otari_web_search and POST /api/v1/search/{tool} run on, for every workspace.",
    empty: "No search tool yet.",
  },
  fetch: {
    title: "Fetch tools",
    add: "Add fetch tool",
    description:
      "What the model's otari_web_fetch, and search hits with no text, are read with.",
    empty: "No fetch tool yet.",
  },
}

/** The organization keys' row key: a tool's name never holds a "/", so no tool can take it. */
const ORGANIZATION_ROW = "/organization"

function rowKey(row: WebToolTableRow): string {
  return row.type === "tool" ? row.tool.name : ORGANIZATION_ROW
}

/** A problem worth a mark: a square dot and a sentence. */
function StatusMark({ children }: { children: string }) {
  return (
    <span className="flex items-center gap-1.5 text-caption">
      <Dot className="bg-warning" />
      {children}
    </span>
  )
}

/** The marks a tool's row carries, shortest first. */
function toolMarks(
  tool: WebToolRow,
  provider: SearchProviderInfo | undefined,
): string[] {
  const marks: string[] = []
  if (!tool.isKeyReadable) marks.push("Key unreadable: check OTARI_SECRET_KEY")
  if (tool.kind === "fetch" && provider?.reports_final_url === false) {
    marks.push("Redirects unchecked against a workspace's domain lists")
  }
  return marks
}

export function PriceCell({ price }: { price: ToolPrice }) {
  switch (price.state) {
    case "pending":
      return <span className="text-muted">…</span>
    case "error":
      return <Badge tone="warn">Could not read</Badge>
    case "unpriced":
      return <Badge tone="warn">Unpriced</Badge>
    case "own":
      return (
        <span className="flex flex-col gap-0.5">
          <span className="tabular-nums">{formatUnitRate(price.perCall)}</span>
          {price.fromConfig ? (
            <span className="text-caption">From config.yml</span>
          ) : null}
          {price.oldKey ? (
            <span className="text-caption">Under its old price key</span>
          ) : null}
        </span>
      )
  }
}

/** What the row's star does: make the tool the default, stop using it, or nothing. */
type DefaultAction =
  | { type: "make"; onPress: () => void }
  | { type: "stop"; onPress: () => void }
  | { type: "none" }

/** The row's actions, and its last connection test. */
function ToolActions({
  tool,
  price,
  defaultAction,
  isSettingDefault,
  onEdit,
  onEditPrice,
  onRemove,
}: {
  tool: WebToolRow
  price: ToolPrice
  defaultAction: DefaultAction
  isSettingDefault: boolean
  onEdit: () => void
  onEditPrice: () => void
  onRemove: () => void
}) {
  const test = useTestSearchTool()
  const isStored = tool.source === "stored"
  const isPriceFromConfig = price.state === "own" && price.fromConfig
  return (
    <div className="flex flex-col items-end gap-1.5">
      <RowActionRow>
        {defaultAction.type === "make" ? (
          <RowAction
            icon={FiStar}
            label="Make default"
            ariaLabel={`Make ${tool.name} the default`}
            isDisabled={isSettingDefault}
            onPress={defaultAction.onPress}
          />
        ) : defaultAction.type === "stop" ? (
          <RowAction
            icon={FiXCircle}
            label="Stop using as default"
            ariaLabel={
              tool.kind === "search"
                ? `Stop using ${tool.name} as the default; the default goes back to the configuration file's, else automatic`
                : `Stop using ${tool.name} as the default; ${BUILTIN_FETCH} takes over`
            }
            isDisabled={isSettingDefault}
            onPress={defaultAction.onPress}
          />
        ) : null}
        <RowAction
          icon={FiActivity}
          label="Test"
          ariaLabel={`Test ${tool.name}`}
          // A key no secret reads cannot be tested; Edit replaces it.
          isDisabled={test.isPending || !tool.isKeyReadable}
          onPress={() =>
            test.mutate({
              name: tool.name,
              body: TEST_INPUT[tool.kind],
            })
          }
        />
        {isStored ? (
          <>
            <RowAction
              icon={FiEdit2}
              label="Edit…"
              ariaLabel={`Edit ${tool.name}`}
              onPress={onEdit}
            />
            <RowAction
              icon={FiTrash2}
              label="Remove…"
              isDestructive
              ariaLabel={`Remove ${tool.name}`}
              onPress={onRemove}
            />
          </>
        ) : isPriceFromConfig ? null : (
          <RowAction
            icon={FiEdit2}
            label="Edit price…"
            ariaLabel={`Edit the price of ${tool.name}`}
            isDisabled={price.state === "pending" || price.state === "error"}
            onPress={onEditPrice}
          />
        )}
      </RowActionRow>
      {isPriceFromConfig && !isStored ? (
        <span className="text-caption">Price in config.yml</span>
      ) : null}
      {test.isPending ? (
        <span className="text-caption">Testing…</span>
      ) : test.data ? (
        <span role="status" className="text-caption">
          {testOutcome(tool.kind, test.data)}
        </span>
      ) : test.error ? (
        <span role="status" className="text-caption text-danger">
          {errorMessage(test.error)}
        </span>
      ) : null}
    </div>
  )
}

/** A tool's details, in the band under its row. */
function ToolDetail({
  tool,
  provider,
  fetchDefault,
}: {
  tool: WebToolRow
  provider: SearchProviderInfo | undefined
  fetchDefault: string
}) {
  const marks = toolMarks(tool, provider)
  const facts: { label: string; value: string }[] = [
    {
      label: "Endpoint",
      value:
        tool.apiBase ||
        (tool.source === "builtin" ? "None" : "The provider's own"),
    },
    ...(tool.kind === "search"
      ? [
          {
            label: "Enriched by",
            value:
              tool.fetchTool === NO_PAGES
                ? NO_PAGES_LABEL
                : tool.fetchTool || `The fetch tool (${fetchDefault})`,
          },
        ]
      : []),
    ...(tool.source === "stored"
      ? [
          {
            label: "Timeout",
            value:
              tool.timeout === undefined
                ? "Gateway default"
                : `${tool.timeout} s`,
          },
          { label: "Options", value: describeOptions(tool.options) },
        ]
      : [
          {
            label: "Defined in",
            value:
              tool.source === "builtin"
                ? "Otari, always present"
                : "config.yml",
          },
        ]),
  ]
  return (
    <div className="otari-gutter flex flex-col gap-3 py-3">
      <dl className="grid gap-3 sm:grid-cols-3">
        {facts.map((fact) => (
          <div key={fact.label} className="flex min-w-0 flex-col gap-1">
            <dt className="text-overline">{fact.label}</dt>
            <dd className="break-words text-caption">{fact.value}</dd>
          </div>
        ))}
      </dl>
      {marks.length > 0 ? (
        <div className="flex flex-col gap-1">
          {marks.map((mark) => (
            <StatusMark key={mark}>{mark}</StatusMark>
          ))}
        </div>
      ) : null}
    </div>
  )
}

export function WebToolsTable({
  kind,
  rows,
  pagination,
  providers,
  defaultName,
  fetchDefault,
  isLoading,
  error,
  onAdd,
  onEdit,
  onEditPrice,
  onEditOrganizationKeyPrice,
  onRemove,
  onSetDefault,
  isSettingDefault,
}: {
  kind: WebToolKind
  rows: readonly WebToolTableRow[]
  pagination: TablePaginationProps
  /** This kind's catalog, for the marks a provider earns its tools. */
  providers: readonly SearchProviderInfo[]
  /** The tool a default names, or `""`. */
  defaultName: string
  /** The fetch tool a search tool that names none is enriched by. */
  fetchDefault: string
  isLoading: boolean
  error: unknown
  onAdd: () => void
  onEdit: (tool: ListedWebTool) => void
  onEditPrice: (tool: ListedWebTool) => void
  onEditOrganizationKeyPrice: () => void
  onRemove: (tool: ListedWebTool) => void
  /** Names the default tool, or clears the setting with `null`. */
  onSetDefault: (name: string | null) => void
  isSettingDefault: boolean
}) {
  const [openKey, setOpenKey] = useState<string | null>(null)
  const copy = COPY[kind]
  const providerOf = (tool: WebToolRow) =>
    providers.find((entry) => entry.id === tool.provider)
  const configCount = rows.filter(
    (row) =>
      row.type === "tool" &&
      (row.tool.source === "config" || row.tool.source === "builtin"),
  ).length
  const toolCount =
    pagination.total === null ? undefined : pagination.total + configCount

  // Fetch names builtin_fetch outright, since a cleared setting falls back to
  // the configuration file's, which may name another tool; builtin_fetch is
  // the one fetch default nothing replaces, so it is never stopped. Search has
  // no value meaning "automatic", so stopping clears the setting.
  const defaultActionOf = (tool: WebToolRow): DefaultAction => {
    if (kind === "fetch" && tool.name === BUILTIN_FETCH) {
      return defaultName === BUILTIN_FETCH
        ? { type: "none" }
        : { type: "make", onPress: () => onSetDefault(BUILTIN_FETCH) }
    }
    if (tool.name === defaultName) {
      return {
        type: "stop",
        onPress: () => onSetDefault(kind === "fetch" ? BUILTIN_FETCH : null),
      }
    }
    return { type: "make", onPress: () => onSetDefault(tool.name) }
  }

  const columns: DataTableColumn<WebToolTableRow>[] = [
    {
      id: "tool",
      header: "Tool",
      isRowHeader: true,
      cell: (row) => {
        if (row.type === "organization") {
          return (
            <span className="flex flex-col gap-0.5">
              <span className="font-medium text-foreground">
                {ORGANIZATION_KEY_ROW[kind].label}
              </span>
              <span className="text-caption">
                {ORGANIZATION_KEY_ROW[kind].role}
              </span>
            </span>
          )
        }
        const { tool } = row
        const marks = toolMarks(tool, providerOf(tool))
        return (
          <span className="flex min-w-0 flex-col gap-0.5">
            <span className="flex flex-wrap items-center gap-2">
              <span className="font-medium text-foreground">{tool.name}</span>
              {tool.name === defaultName ? (
                <Badge tone="muted">Default</Badge>
              ) : null}
              {tool.source === "builtin" ? (
                <Badge tone="muted">Built in</Badge>
              ) : null}
              {tool.source === "config" ? (
                <Badge tone="muted">config.yml</Badge>
              ) : null}
              {tool.overridesConfig ? (
                <Badge tone="muted">Overrides config.yml</Badge>
              ) : null}
            </span>
            <span className="break-words text-caption">
              {tool.source === "builtin"
                ? "Otari's own fetcher"
                : tool.apiBase
                  ? `${tool.provider} · ${tool.apiBase}`
                  : tool.provider}
            </span>
            {marks.length > 0 ? <StatusMark>{marks[0]}</StatusMark> : null}
          </span>
        )
      },
    },
    {
      id: "key",
      header: "API key",
      cell: (row) =>
        row.type === "organization" ? null : row.tool.last4 ? (
          <code className="text-muted">••••{row.tool.last4}</code>
        ) : (
          <span className="text-muted">
            {row.tool.source === "builtin"
              ? "Not needed"
              : row.tool.hasKey
                ? "In config.yml"
                : "None"}
          </span>
        ),
    },
    {
      id: "price",
      header: "Price per call",
      cell: (row) => <PriceCell price={row.price} />,
    },
    {
      id: "actions",
      header: "Actions",
      align: "end",
      cell: (row) =>
        row.type === "organization" ? (
          <RowActionRow>
            <RowAction
              icon={FiEdit2}
              label="Edit price…"
              ariaLabel={`Edit the price of ${ORGANIZATION_KEY_ROW[kind].label}`}
              isDisabled={
                row.price.state === "pending" || row.price.state === "error"
              }
              onPress={onEditOrganizationKeyPrice}
            />
          </RowActionRow>
        ) : (
          <ToolActions
            tool={row.tool}
            price={row.price}
            defaultAction={defaultActionOf(row.tool)}
            isSettingDefault={isSettingDefault}
            onEdit={() => onEdit(row.tool)}
            onEditPrice={() => onEditPrice(row.tool)}
            onRemove={() => onRemove(row.tool)}
          />
        ),
    },
  ]

  return (
    <Section>
      <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex flex-col gap-1">
          <h2 className="text-title">
            {copy.title}
            {isLoading || toolCount === undefined ? null : (
              <span className="font-normal text-subtle"> ({toolCount})</span>
            )}
          </h2>
          <p className="max-w-prose text-sm text-muted">{copy.description}</p>
        </div>
        <Button
          variant="primary"
          className="min-h-11 shrink-0 md:min-h-9"
          onPress={onAdd}
        >
          {copy.add}
        </Button>
      </div>
      {error ? <ErrorBanner error={error} /> : null}
      <DataTable
        ariaLabel={copy.title}
        columns={columns}
        rows={[...rows]}
        getRowKey={rowKey}
        isLoading={isLoading}
        emptyContent={copy.empty}
        mobileLayout="cards"
        onRowAction={(key) =>
          key === ORGANIZATION_ROW
            ? undefined
            : setOpenKey((current) => (current === key ? null : key))
        }
        detailKey={openKey}
        renderDetail={(row) =>
          row.type === "tool" ? (
            <ToolDetail
              tool={row.tool}
              provider={providerOf(row.tool)}
              fetchDefault={fetchDefault}
            />
          ) : null
        }
      />
      <TablePagination {...pagination} />
    </Section>
  )
}
