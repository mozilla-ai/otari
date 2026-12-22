import { buttonVariants } from "@heroui/react"
import { Link, useLocation, useNavigate } from "@tanstack/react-router"
import type { ReactNode } from "react"
import { useState } from "react"
import type { SortDescriptor } from "react-aria-components"
import { FiCheck, FiEdit2, FiMinus, FiTag } from "react-icons/fi"

import type { CatalogModelDetail, CatalogOffering } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { CopyableValue } from "@/design-system/actions/CopyField"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Badge } from "@/design-system/indicators/Badge"
import { Dot } from "@/design-system/indicators/Dot"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { Segmented } from "@/design-system/navigation/Segmented"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import { ChangeFiltersLink } from "@/features/models/ChangeFiltersLink"
import {
  CAPABILITY_LABELS,
  credentialLabel,
  MODALITY_LABELS,
  priceSourceLabel,
} from "@/features/models/catalog"
import { ModelDetailsDialog } from "@/features/models/ModelDetailsDialog"
import { OfferingPriceRules } from "@/features/models/OfferingPriceRules"
import {
  formatPricedRate,
  hasOutputRate,
  type PricingUnit,
  pricesMadeMedia,
  pricingUnitOf,
} from "@/features/models/pricingUnit"
import {
  publicCatalogHref,
  rememberModel,
} from "@/features/models/publicCatalog"
import { UseModelDrawer } from "@/features/models/UseModelDrawer"
import { canManage } from "@/features/organization/roles"
import {
  countOf,
  storedFilters,
} from "@/features/workspaces/access/providerFilters"
import { useCatalogModel, useSetModelOverride } from "@/shared/api/models"
import {
  useDeploymentOperator,
  useOrganizationContext,
  useOrganizationProviderFilters,
} from "@/shared/api/organizations"
import { useWorkspaceProviderFilters } from "@/shared/api/workspaces"
import { BackAnchor, BackLink } from "@/shared/components/BackLink"
import { ProviderMark } from "@/shared/components/marks/BrandMark"
import { followInAppLink, routeHref } from "@/shared/helpers/appLocation"
import {
  formatContext,
  formatLatency,
  formatRate,
  formatReleaseDate,
  formatThroughput,
} from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"
import {
  FILTERED_INK,
  filterRule,
  filterTag,
  type LevelFilters,
} from "./filterNotes"
import { providerModelId } from "./modelKey"

function Stat({
  label,
  value,
  caption,
}: {
  label: string
  value: ReactNode
  caption?: string
}) {
  return (
    <div className="flex flex-col gap-1 border border-border bg-surface px-4 py-3">
      <span className="text-overline">{label}</span>
      <span className="text-body tabular-nums">{value}</span>
      {caption ? <span className="text-caption">{caption}</span> : null}
    </div>
  )
}

/** The cheapest base token rate among `offerings` on one side, and who offers it. */
function cheapest(
  offerings: readonly CatalogOffering[],
  side: "input" | "output",
): { rate: number; provider: string } | undefined {
  let best: { rate: number; provider: string } | undefined
  for (const offering of offerings) {
    if (pricingUnitOf(offering.pricing?.unit) !== "token") continue
    const rate =
      side === "input"
        ? offering.pricing?.input_price_per_million
        : offering.pricing?.output_price_per_million
    if (rate == null) continue
    if (best === undefined || rate < best.rate) {
      best = { rate, provider: offering.provider }
    }
  }
  return best
}

/**
 * What the organization's filters leave of a model: the cheapest rates among
 * the offerings it may call, and how many providers those are. Shown only
 * where a filter has set an offering aside, and "—" where none is left.
 */
function isFilteredByWorkspace(offering: CatalogOffering): boolean {
  return offering.filtered_by === "workspace"
}

function FilteredStats({
  offerings,
}: {
  offerings: readonly CatalogOffering[]
}) {
  const allowed = offerings.filter((offering) => !offering.provider_filtered)
  const providers = (list: readonly CatalogOffering[]) =>
    new Set(list.map((offering) => offering.provider)).size
  const narrowed = offerings.some(isFilteredByWorkspace)
  const stat = (label: string, side: "input" | "output") => {
    const best = cheapest(allowed, side)
    return (
      <Stat
        label={label}
        value={best ? formatRate(best.rate) : "—"}
        caption={
          best
            ? `per 1M tokens, on ${providerDisplayName(best.provider)}`
            : allowed.length === 0
              ? "no allowed provider"
              : "no token price"
        }
      />
    )
  }
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
      {stat("Input from", "input")}
      {stat("Output from", "output")}
      <Stat
        label="Providers"
        value={`${providers(allowed)} of ${providers(offerings)}`}
        caption={
          narrowed
            ? "allowed in this workspace"
            : "allowed for your organization"
        }
      />
    </div>
  )
}

/**
 * Which price list an offering's rate came from, as a dot and a word.
 *
 * The organization's own rate is the one deliberate choice on the row and takes
 * the accent dot; a custom deployment rate and a models.dev default are facts
 * about the deployment and read muted; unpriced is the absence and reads
 * subtle. The accent is data ink, not a way to say "look here".
 */
function SourceMark({ source }: { source: CatalogOffering["price_source"] }) {
  const word = priceSourceLabel(source)
  const dot =
    source === "organization"
      ? "bg-accent"
      : source === "deployment"
        ? "bg-foreground"
        : "bg-text-subtle"
  const ink =
    source === "organization" || source === "deployment"
      ? "text-foreground"
      : source === "defaults"
        ? "text-muted"
        : "text-subtle"
  return (
    <span className={`flex items-center gap-2 text-mono-caption ${ink}`}>
      <Dot className={dot} />
      {word.toUpperCase()}
    </span>
  )
}

function rate(value: number | null | undefined): string {
  // An em dash rather than $0.00: an offering with no cache-read rate is not
  // one that reads cache for free.
  return value == null ? "—" : formatRate(value)
}

function RateCell({
  metered,
  unit,
}: {
  metered: number | null | undefined
  /** What the offering's price is per; a non-token rate names its unit. */
  unit: PricingUnit
}) {
  return (
    // One line, so a rate and its unit ("$5.00 / 1M") never part.
    <span className="text-mono-caption whitespace-nowrap">
      {metered == null ? "—" : formatPricedRate(metered, unit)}
    </span>
  )
}

/** Whether any offering carries how fast it answered the organization lately. */
function hasSpeed(offerings: readonly CatalogOffering[]): boolean {
  return offerings.some((offering) => offering.speed_7d != null)
}

/**
 * `model` with the measured speed carried over from a read that asked for it.
 *
 * The speed comes from a second read of the same model, and the two invalidate
 * and expire apart: that read can outlive its request, as it does when the page
 * is left and returned to with the cache still warm, and it is stale for as
 * long as a write takes to refresh the other. So it is never the model: every
 * detail stays the one the page is rendering, and only `speed_7d` is taken,
 * offering by offering. A detail change saved while measured speed is on show
 * therefore lands at once, and the offerings here are the ones it just
 * described, so an offering it dropped takes no speed with it.
 */
function withMeasuredSpeed(
  model: CatalogModelDetail,
  measured: CatalogModelDetail | undefined,
): CatalogModelDetail {
  if (!measured) return model
  const speed = new Map(
    measured.offerings.map((offering) => [
      offering.selector,
      offering.speed_7d,
    ]),
  )
  return {
    ...model,
    offerings: model.offerings.map((offering) => ({
      ...offering,
      speed_7d: speed.get(offering.selector) ?? offering.speed_7d,
    })),
  }
}

/** The typical request, or the slow tail every 20th request falls into. */
type Percentile = "p50" | "p95"

const PERCENTILES: { value: Percentile; label: string }[] = [
  { value: "p50", label: "P50" },
  { value: "p95", label: "P95" },
]

type SpeedColumn = "latency" | "throughput"

/** Each speed column's header, the figure it reads at a percentile, and how it prints. */
const SPEED_COLUMNS: Record<
  SpeedColumn,
  {
    header: string
    read: (
      speed: NonNullable<CatalogOffering["speed_7d"]>,
      percentile: Percentile,
    ) => number | null
    format: (value: number) => string
  }
> = {
  latency: {
    header: "Latency",
    read: (speed, percentile) =>
      percentile === "p50" ? speed.ttft_ms_p50 : speed.ttft_ms_p95,
    format: formatLatency,
  },
  throughput: {
    header: "Throughput",
    read: (speed, percentile) =>
      percentile === "p50"
        ? speed.output_tokens_per_second_p50
        : speed.output_tokens_per_second_p95,
    format: formatThroughput,
  },
}

function speedOf(
  offering: CatalogOffering,
  column: SpeedColumn,
  percentile: Percentile,
): number | null {
  const speed = offering.speed_7d
  return speed ? SPEED_COLUMNS[column].read(speed, percentile) : null
}

/** An offering with its base rates lifted out, for the table's sort. */
interface OfferingRow {
  offering: CatalogOffering
  input: number | null
  output: number | null
}

/**
 * Each base rate on the side it bills, as the provider tables show it: media the
 * model makes under Output, a minute of audio's two rates on their own sides,
 * and every other non-token price, which is one rate, under Input.
 */
function offeringRow(
  offering: CatalogOffering,
  type: string | null | undefined,
): OfferingRow {
  const unit = pricingUnitOf(offering.pricing?.unit)
  const input = offering.pricing?.input_price_per_million ?? null
  const output = offering.pricing?.output_price_per_million ?? null
  if (unit === "token") return { offering, input, output }
  if (pricesMadeMedia(unit, type))
    return { offering, input: null, output: input }
  return { offering, input, output: hasOutputRate(unit) ? output : null }
}

type OfferingSortColumn =
  | "provider"
  | "input"
  | "outputPrice"
  | "cacheRead"
  | SpeedColumn
  | "context"

function compareOfferings(
  column: OfferingSortColumn,
  direction: "asc" | "desc",
  percentile: Percentile,
): (a: OfferingRow, b: OfferingRow) => number {
  const sign = direction === "asc" ? 1 : -1
  const byProvider = (a: OfferingRow, b: OfferingRow) =>
    a.offering.provider.localeCompare(b.offering.provider)
  const pick = (row: OfferingRow): number | string | null => {
    switch (column) {
      case "provider":
        return row.offering.provider
      case "input":
        return row.input
      case "outputPrice":
        return row.output
      case "cacheRead":
        return row.offering.pricing?.cache_read_price_per_million ?? null
      case "latency":
      case "throughput":
        return speedOf(row.offering, column, percentile)
      default:
        return row.offering.context_window ?? null
    }
  }
  return (a, b) => {
    const av = pick(a)
    const bv = pick(b)
    if (av == null && bv == null) return byProvider(a, b)
    if (av == null) return 1
    if (bv == null) return -1
    const order = av < bv ? -1 : av > bv ? 1 : 0
    return order * sign || byProvider(a, b)
  }
}

function offeringColumns({
  canOverride,
  isOperator,
  withSpeed,
  percentile,
  withSource,
  filters,
  vendor,
  onEditDetails,
  onSetRate,
}: {
  /** The lists that name the rule which set an offering aside. */
  filters: LevelFilters
  vendor: string | null
  canOverride: boolean
  isOperator: boolean
  withSpeed: boolean
  percentile: Percentile
  withSource: boolean
  onEditDetails: (offering: CatalogOffering) => void
  onSetRate: (offering: CatalogOffering) => void
}): DataTableColumn<OfferingRow>[] {
  // Lane order is what a laptop sees without scrolling: the provider and its
  // selector, then the prices the page exists to compare, then where each came
  // from. Limits sit past the fold, since a model's limits are mostly the
  // model's and the header above already says them.
  const columns: DataTableColumn<OfferingRow>[] = [
    {
      id: "provider",
      header: "Provider",
      isRowHeader: true,
      allowsSorting: true,
      cell: ({ offering: row }) => (
        // The provider's own model ID sits on a second line, so two offerings on
        // one provider (Bedrock's regional profiles) read apart at a glance.
        // On a phone the held lane wraps, so it does not take most of the
        // screen from the prices scrolling beside it.
        <span className="text-body flex items-center gap-2 whitespace-nowrap max-md:whitespace-normal">
          {/* Keyed on the type rather than the instance, which is what the
              instance is named after until an operator renames it. The name
              stays the instance either way, and the type is still spelled out
              below when the two differ. */}
          <ProviderMark
            providerId={row.provider_type || row.provider}
            label={providerDisplayName(row.provider)}
          />
          <span className="flex flex-col">
            <span>
              {providerDisplayName(row.provider)}
              <span className="text-caption">
                {" · "}
                {row.provider_type !== row.provider
                  ? `${providerDisplayName(row.provider_type)} · `
                  : ""}
                {credentialLabel(row.credential)}
                {row.zero_data_retention ? " · Zero data retention" : ""}
                {row.quantization ? ` · ${row.quantization}` : ""}
              </span>
            </span>
            <code className="text-caption font-mono max-md:[overflow-wrap:anywhere]">
              {providerModelId(row.selector)}
            </code>
            {row.provider_filtered ? (
              <span className="pt-1">
                <Badge tone="muted">
                  {filterTag(filterRule(filters, row, vendor), row)}
                </Badge>
              </span>
            ) : null}
          </span>
        </span>
      ),
    },
    {
      id: "input",
      header: "Input",
      align: "end",
      allowsSorting: true,
      cell: (row) => (
        <RateCell
          metered={row.input}
          unit={pricingUnitOf(row.offering.pricing?.unit)}
        />
      ),
    },
    {
      id: "outputPrice",
      header: "Output",
      align: "end",
      allowsSorting: true,
      cell: (row) => (
        <RateCell
          metered={row.output}
          unit={pricingUnitOf(row.offering.pricing?.unit)}
        />
      ),
    },
    {
      id: "cacheRead",
      header: "Cache read / 1M",
      align: "end",
      allowsSorting: true,
      cell: ({ offering: row }) => (
        <span className="text-mono-caption">
          {rate(row.pricing?.cache_read_price_per_million)}
        </span>
      ),
    },
    // Measured on the organization's own requests, so an offering it has not
    // called enough reads as unknown rather than as slow.
    ...(withSpeed
      ? (["latency", "throughput"] as const).map((column) => ({
          id: column,
          header: SPEED_COLUMNS[column].header,
          align: "end" as const,
          allowsSorting: true,
          cell: ({ offering: row }: OfferingRow) => {
            const value = speedOf(row, column, percentile)
            return (
              <span className="text-mono-caption whitespace-nowrap">
                {value == null ? "—" : SPEED_COLUMNS[column].format(value)}
              </span>
            )
          },
        }))
      : []),
    ...(withSource
      ? [
          {
            id: "source",
            header: "Price from",
            cell: ({ offering: row }: OfferingRow) => (
              <SourceMark source={row.price_source} />
            ),
          },
        ]
      : []),
    {
      id: "context",
      header: "Context / max out",
      align: "end",
      allowsSorting: true,
      cell: ({ offering: row }) => {
        const set =
          row.metadata_override?.context_window != null ||
          row.metadata_override?.max_output_tokens != null
        return (
          <span className="flex flex-col items-end">
            <span className="text-mono-caption whitespace-nowrap">
              {formatContext(row.context_window)} /{" "}
              {formatContext(row.max_output_tokens)}
            </span>
            {set ? (
              <span className="whitespace-nowrap text-caption text-subtle">
                {row.credential === "organization"
                  ? "Set by your organization"
                  : "Set by the operator"}
              </span>
            ) : null}
          </span>
        )
      },
    },
  ]
  // On the subtle ink rung rather than faded, so its prices stay readable
  // beside its tag.
  for (const column of columns) {
    const cell = column.cell
    column.cell = (row) =>
      row.offering.provider_filtered ? (
        <span className={`contents ${FILTERED_INK}`}>{cell(row)}</span>
      ) : (
        cell(row)
      )
  }
  if (canOverride || isOperator) {
    // The gateway refuses a rate override on a deployment instance.
    columns.push({
      id: "actions",
      header: "Actions",
      align: "end",
      cell: ({ offering: row }) => {
        const own = row.credential === "organization"
        const editDetails = own ? canOverride : isOperator
        const name = `${providerDisplayName(row.provider)} ${providerModelId(row.selector)}`
        return (
          <RowActionRow>
            {!own && canOverride ? (
              <span className="text-caption text-subtle whitespace-nowrap">
                Deployment priced
              </span>
            ) : null}
            {own && canOverride ? (
              <RowAction
                icon={FiTag}
                label="Set your rate…"
                ariaLabel={`Set your rate for ${name}`}
                onPress={() => onSetRate(row)}
              />
            ) : null}
            {editDetails ? (
              <RowAction
                icon={FiEdit2}
                label="Edit details…"
                ariaLabel={`Edit details for ${name}`}
                onPress={() => onEditDetails(row)}
              />
            ) : null}
          </RowActionRow>
        )
      },
    })
  }
  return columns
}

/** Back to the Models list, with its search and filters when it opened this page. */
function CatalogBackLink() {
  const search = useLocation({
    select: (location) => location.state.catalogSearch,
  })
  return <BackLink to="/models" search={search ?? {}} label="Models" />
}

export function ModelDetailView({
  modelId,
  publicView = false,
}: {
  modelId: string
  /** Ahead of a session: nothing to link through, and the rates are the deployment's list. */
  publicView?: boolean
}) {
  const organization = useOrganizationContext(!publicView)
  const { open_signup } = useDeployment()
  const { recordEvent } = useTelemetry()
  // Not a pricing authority here: rates are set per model on Providers, which
  // answers to the organization role. It decides the two hints below that point
  // at deployment-wide pages.
  const operator = useDeploymentOperator(!publicView)
  const isOperator = !publicView && operator.isOperator
  // Includes an operator: on a single-tenant deployment they are also the
  // organization's owner, and excluding them would leave the one caller who can
  // set a rate without the action to set it.
  const canOverride = !publicView && canManage(organization.data)
  // The offerings the selected workspace may call, as the list beside it shows.
  const workspace = useSelectedWorkspace()
  const selected = useCatalogModel(
    modelId,
    workspace.selected?.workspace_id ?? "",
    workspace.isSettled,
  )
  // The model the viewer asked to see measured speed for; the page stays
  // mounted from one model to the next, and a click covers only the one it was on.
  const [speedFor, setSpeedFor] = useState<string | undefined>(undefined)
  const isSpeedRequested = speedFor === modelId
  // The same model with how fast each offering answered the organization, read
  // only once asked for: it comes from the organization's usage rows, which a
  // busy organization takes seconds to read, so the page does not wait on it.
  const measured = useCatalogModel(
    modelId,
    workspace.selected?.workspace_id ?? "",
    workspace.isSettled && isSpeedRequested && !publicView,
    true,
  )
  const orgFilters = useOrganizationProviderFilters(
    !publicView && canManage(organization.data),
  )
  const workspaceFilters = useWorkspaceProviderFilters(
    publicView ? null : (workspace.selected?.workspace_id ?? null),
  )
  const filters = {
    organization: storedFilters(orgFilters.data),
    workspace: storedFilters(workspaceFilters.data),
  }
  const [quantization, setQuantization] = useState("all")
  const [useModel, setUseModel] = useState(false)
  const [editing, setEditing] = useState<CatalogOffering | undefined>(undefined)
  const setOverride = useSetModelOverride()
  const navigate = useNavigate()
  const [sort, setSort] = useState<{
    column: OfferingSortColumn
    direction: "asc" | "desc"
  }>({ column: "input", direction: "asc" })
  const [percentile, setPercentile] = useState<Percentile>("p50")

  // A disabled query still hands back what it cached, so the speed is taken
  // only once this visit asked for it.
  const requestedSpeed = isSpeedRequested ? measured.data : undefined
  const model = selected.data
    ? withMeasuredSpeed(selected.data, requestedSpeed)
    : requestedSpeed
  const recordUseModel = (id: string) =>
    recordEvent(TELEMETRY_EVENTS.USE_MODEL_CLICKED, {
      model: id,
      signed_in: !publicView,
    })
  // Only a failure with nothing to show replaces the page. A background
  // refetch that fails (every pricing, provider, alias and settings write
  // invalidates this key) keeps the rendered model and says so above it.
  if (selected.isError && !model) {
    return (
      <div className="flex flex-col gap-6">
        {publicView ? (
          <BackAnchor
            href={publicCatalogHref()}
            onClick={followInAppLink}
            label="Models"
          />
        ) : (
          <CatalogBackLink />
        )}
        <ErrorBanner error={selected.error} />
      </div>
    )
  }
  if (selected.isPending || !model) {
    return <PageLoading label="Loading model…" />
  }

  const quantizations = [
    ...new Set(
      model.offerings
        .map((model) => model.quantization)
        .filter((query): query is string => !!query),
    ),
  ]
  const withSpeed = !publicView && hasSpeed(model.offerings)
  // A refetch can drop the speed columns while one of them is the sort.
  const activeSort =
    !withSpeed && (sort.column === "latency" || sort.column === "throughput")
      ? ({ column: "input", direction: "asc" } as const)
      : sort
  const rows: OfferingRow[] = model.offerings
    .filter(
      (offering) =>
        quantization === "all" || offering.quantization === quantization,
    )
    .map((offering) => offeringRow(offering, model.type))
    .sort(compareOfferings(activeSort.column, activeSort.direction, percentile))
  const unpriced = model.offerings.filter(
    (model) => model.pricing === null,
  ).length
  const defaultPricing = model.default_pricing
  // A model models.dev does not describe has every flag false, so all false
  // reads as unknown rather than as five refusals.
  const hasCapabilities = CAPABILITY_LABELS.some(
    ({ key }) => model.capabilities[key],
  )
  const modalities = (list: string[]) =>
    list.length === 0
      ? "—"
      : list.map((model) => MODALITY_LABELS[model] ?? model).join(", ")
  const title = model.vendor ? `${model.vendor}: ${model.name}` : model.name
  const isHidden = !publicView && model.hidden_by_provider_filters
  const allowedCount = model.offerings.filter(
    (offering) => !offering.provider_filtered,
  ).length
  const isFiltered =
    !publicView && (isHidden || allowedCount < model.offerings.length)
  const narrowed = model.offerings.some(isFilteredByWorkspace)
  const filteredFor = narrowed ? "this workspace" : "your organization"
  const sortDescriptor: SortDescriptor = {
    column: activeSort.column,
    direction: activeSort.direction === "asc" ? "ascending" : "descending",
  }

  return (
    <div className="flex flex-col gap-6">
      {publicView ? (
        <BackAnchor
          href={publicCatalogHref()}
          onClick={followInAppLink}
          label="Models"
        />
      ) : (
        <CatalogBackLink />
      )}

      {selected.isError ? <ErrorBanner error={selected.error} /> : null}
      {isHidden && workspace.selected ? (
        <InfoBanner>
          No provider {filteredFor} allows serves this model.{" "}
          <ChangeFiltersLink
            workspaceId={narrowed ? workspace.selected.workspace_id : undefined}
          />
        </InfoBanner>
      ) : null}

      <header className="flex flex-col gap-3">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex min-w-0 flex-col gap-2">
            <h1 className="text-display break-words">{title}</h1>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <CopyableValue value={model.id} label="model id">
                <code className="text-mono-caption">{model.id}</code>
              </CopyableValue>
              {model.open_weights ? (
                <Badge tone="muted">Open weights</Badge>
              ) : null}
              {model.deprecated ? <Badge tone="warn">Deprecated</Badge> : null}
            </div>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-x-5 gap-y-3">
            {canOverride ? (
              <Link
                to="/organization/provider-keys"
                className="inline-flex min-h-9 items-center text-sm text-link hover:text-link-hover"
              >
                Providers
              </Link>
            ) : null}
            {model.offerings.length === 0 || isHidden ? null : publicView ? (
              // Signup where the deployment offers it, sign-in otherwise; the
              // model is reopened once the new session starts.
              <a
                href={routeHref(open_signup ? "/signup" : "/")}
                onClick={(event) => {
                  recordUseModel(model.id)
                  rememberModel(model.id)
                  followInAppLink(event)
                }}
                className={buttonVariants({ variant: "primary" })}
              >
                Use this model
              </a>
            ) : (
              <Button
                variant="primary"
                onPress={() => {
                  recordUseModel(model.id)
                  setUseModel(true)
                }}
              >
                Use this model
              </Button>
            )}
          </div>
        </div>
        {model.description ? (
          <p className="max-w-prose text-sm text-foreground">
            {model.description}
          </p>
        ) : null}
        {isFiltered ? <FilteredStats offerings={model.offerings} /> : null}
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
          <Stat
            label="Modalities"
            value={`${modalities(model.input_modalities)} → ${modalities(model.output_modalities)}`}
          />
          <Stat
            label="Context"
            value={
              model.context_window == null
                ? "—"
                : `up to ${formatContext(model.context_window)}`
            }
          />
          <Stat
            label="Max output"
            value={
              model.max_output_tokens == null
                ? "—"
                : `up to ${formatContext(model.max_output_tokens)}`
            }
          />
          <Stat
            label="Released"
            value={formatReleaseDate(model.release_date)}
          />
          <Stat label="Knowledge" value={model.knowledge_cutoff ?? "—"} />
        </div>
        <section
          aria-labelledby="model-capabilities"
          className="flex flex-wrap items-center gap-x-5 gap-y-2"
        >
          <h2 id="model-capabilities" className="text-overline">
            Capabilities
          </h2>
          {hasCapabilities ? (
            <ul className="flex flex-wrap items-center gap-x-5 gap-y-2">
              {CAPABILITY_LABELS.map(({ key, label, description }) => {
                const supported = model.capabilities[key]
                return (
                  <li key={key}>
                    <Tooltip
                      content={
                        // HeroUI's tooltip breaks anywhere, which splits a
                        // sentence mid-word.
                        <span className="break-normal">{description}</span>
                      }
                    >
                      <span
                        className={`inline-flex cursor-default items-center gap-1.5 text-sm ${supported ? "text-foreground" : "text-subtle"}`}
                      >
                        {supported ? (
                          <FiCheck aria-hidden className="shrink-0" />
                        ) : (
                          <FiMinus aria-hidden className="shrink-0" />
                        )}
                        {label}
                        <span className="sr-only">
                          {supported ? ": supported" : ": not supported"}
                        </span>
                      </span>
                    </Tooltip>
                  </li>
                )
              })}
            </ul>
          ) : (
            <span className="text-caption text-subtle">
              No capability metadata for this model.
            </span>
          )}
        </section>
      </header>

      <div className="border-t border-border" />

      <div className="flex min-w-0 flex-col gap-10">
        <section
          id="providers"
          aria-labelledby="providers-title"
          className="flex scroll-mt-4 flex-col gap-3"
        >
          <div className="flex flex-col gap-1">
            <h2 id="providers-title" className="text-heading">
              Providers
            </h2>
            <p className="max-w-prose text-sm text-muted">
              Several providers serve the same model. Each row is one offering:
              {publicView
                ? " what it costs. "
                : ` what you pay and where that price comes from. "Use this model" has the request to send, to the gateway's pick or a provider you pin. `}
              {isFiltered
                ? `${countOf(allowedCount, "offering")} ${filteredFor} can use, of ${model.offerings.length}; ${narrowed ? "provider filters" : "its filters"} set aside the rest. Cheapest first.`
                : `${model.offering_count} on ${countOf(model.provider_count, "provider")}, cheapest first.`}
              {withSpeed
                ? " Latency (time to first token) and throughput are your own requests over 7 days."
                : null}
            </p>
          </div>
          {/* No card: the table sits on the canvas, bounded by its own rules
              (design/data.md). */}
          <div className="flex min-w-0 flex-col gap-4">
            {quantizations.length > 0 || withSpeed || !publicView ? (
              <div className="otari-toolbar flex flex-wrap items-center gap-2">
                {quantizations.length > 0 ? (
                  <FilterSelect
                    ariaLabel="Filter quantization"
                    value={quantization}
                    onChange={setQuantization}
                    options={[
                      { value: "all", label: "Any quantization" },
                      ...quantizations.map((query) => ({
                        value: query,
                        label: query,
                      })),
                    ]}
                  />
                ) : null}
                {withSpeed ? (
                  <Segmented
                    label="Latency and throughput percentile"
                    options={PERCENTILES}
                    value={percentile}
                    onChange={(next) =>
                      setPercentile(next === "p95" ? "p95" : "p50")
                    }
                  />
                ) : null}
                {/* Asked for, not merely answered: a cached read stays successful
                    while the query it belongs to is off again, and the button is
                    what asks for it. It stays on show until the request this
                    visit made lands, so a failed one can be asked again. */}
                {publicView ||
                (isSpeedRequested && measured.isSuccess) ? null : (
                  <Button
                    size="sm"
                    variant="ghost"
                    isPending={measured.isFetching}
                    onPress={() =>
                      isSpeedRequested
                        ? void measured.refetch()
                        : setSpeedFor(modelId)
                    }
                  >
                    Show measured speed
                  </Button>
                )}
                {isSpeedRequested && measured.isSuccess && !withSpeed ? (
                  <span className="text-caption">
                    Not enough of your requests in the last 7 days to measure.
                  </span>
                ) : null}
              </div>
            ) : null}
            {measured.isError ? <ErrorBanner error={measured.error} /> : null}
            <TableScrollFrame className="otari-offerings-table">
              <DataTable
                ariaLabel={`Offerings of ${model.name}`}
                columns={offeringColumns({
                  canOverride,
                  isOperator,
                  withSpeed,
                  percentile,
                  withSource: !publicView,
                  filters,
                  vendor: model.vendor,
                  onEditDetails: setEditing,
                  onSetRate: (offering) =>
                    void navigate({
                      to: "/organization/provider-keys",
                      search: { override: offering.selector },
                    }),
                })}
                rows={rows}
                getRowKey={(row) => row.offering.selector}
                sortDescriptor={sortDescriptor}
                onSortChange={(descriptor) =>
                  setSort({
                    column: String(descriptor.column) as OfferingSortColumn,
                    direction:
                      descriptor.direction === "ascending" ? "asc" : "desc",
                  })
                }
                emptyContent="No provider you can use serves this model."
              />
            </TableScrollFrame>
          </div>
          {unpriced > 0 && defaultPricing === false ? (
            <p className="text-caption">
              Default pricing is off, so an offering with no stored rate is
              unpriced.
              {isOperator ? " Both switches live on Settings." : ""}
            </p>
          ) : null}
        </section>
        <OfferingPriceRules offerings={model.offerings} />
      </div>
      {editing === undefined ? null : (
        <ModelDetailsDialog
          key={editing.selector}
          isOpen
          onOpenChange={(open) => {
            if (!open) setEditing(undefined)
          }}
          current={editing.metadata_override ?? undefined}
          limits={editing}
          scope={
            editing.credential === "organization"
              ? `Applies to everyone in ${organization.data?.organization.name ?? "your organization"} who uses ${editing.selector}.`
              : `Applies to everyone who uses ${editing.selector}.`
          }
          onSubmit={(body) =>
            setOverride
              .mutateAsync({
                owner:
                  editing.credential === "organization"
                    ? "organization"
                    : "deployment",
                selector: editing.selector,
                body,
              })
              .then(() => setEditing(undefined))
          }
        />
      )}
      {publicView ? null : (
        <UseModelDrawer
          model={model}
          filters={filters}
          isOpen={useModel}
          onOpenChange={setUseModel}
        />
      )}
    </div>
  )
}

/** The model page on the router. */
export function ModelDetailPage({ modelId }: { modelId: string }) {
  return <ModelDetailView modelId={modelId} />
}
