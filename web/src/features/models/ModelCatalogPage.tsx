import { Button } from "@heroui/react"
import {
  type HistoryState,
  Link,
  useNavigate,
  useRouter,
  useSearch,
} from "@tanstack/react-router"
import type { ReactNode } from "react"
import { useEffect, useEffectEvent, useMemo, useState } from "react"
import type { SortDescriptor } from "react-aria-components"
import { FiChevronDown } from "react-icons/fi"

import type { CatalogFacets, CatalogModelSummary } from "@/client"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { TablePagination } from "@/design-system/data/TablePagination"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { INPUT_CLASS } from "@/design-system/forms/inputClass"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { Badge } from "@/design-system/indicators/Badge"
import { Collection } from "@/design-system/layout/Collection"
import { PageStack } from "@/design-system/layout/PageStack"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { Segmented } from "@/design-system/navigation/Segmented"
import { EU, GLOBAL } from "@/features/hostedProviders/dataLocations"
import { ChangeFiltersLink } from "@/features/models/ChangeFiltersLink"
import {
  activeFilterCount,
  CAPABILITY_FILTERS,
  CATALOG_URL_DEFAULTS,
  type CatalogFilters,
  type CatalogListState,
  type CatalogSortColumn,
  CONTEXT_OPTIONS,
  catalogListFromUrl,
  catalogRequest,
  catalogUrlChanges,
  dataLocationOptions,
  EMPTY_FILTERS,
  hostedInLabel,
  listedPrices,
  listedRate,
  MODALITIES,
  MODALITY_LABELS,
  MODEL_TYPE_LABELS,
  makerKeyOf,
  modelTypeOptions,
  PRICE_OPTIONS,
  PRICING_OPTIONS,
  providerOptions,
  RELEASE_OPTIONS,
  SEARCH_MAX_LENGTH,
  SORT_OPTIONS,
  SOURCE_OPTIONS,
  vendorOptions,
} from "@/features/models/catalog"
import { FILTERED_INK } from "@/features/models/filterNotes"
import { publicCatalogHref } from "@/features/models/publicCatalog"
import { canManage } from "@/features/organization/roles"
import {
  clippedList,
  countOf,
  filterOptions,
  filterPayload,
  filtersSummary,
  hasFilters,
  labelOf,
  restrictionMode,
  storedFilters,
} from "@/features/workspaces/access/providerFilters"
import { useCatalog, useProviderFilterPreview } from "@/shared/api/models"
import {
  useOrganizationContext,
  useOrganizationProviderFilters,
} from "@/shared/api/organizations"
import { useWorkspaceProviderFilters } from "@/shared/api/workspaces"
import {
  anyMakerMark,
  anyProviderMark,
  MakerMark,
  ProviderMark,
} from "@/shared/components/marks/BrandMark"
import { followInAppLink } from "@/shared/helpers/appLocation"
import {
  formatContext,
  formatNumber,
  formatReleaseDate,
} from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import type { DashboardSearch } from "@/shared/helpers/search"
import { useUrlState } from "@/shared/helpers/urlState"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDebounced } from "@/shared/hooks/useDebounced"

// `ModelCatalogView` also renders before a session as `PublicCatalogPage`, with
// no router or organization, so it takes its navigation as props.

function SearchInput({
  value,
  onChange,
}: {
  value: string
  onChange: (value: string) => void
}) {
  // While focused, the field shows its own draft: the router commits the URL
  // after the keystroke's event, so a field bound to it straight reverts for a
  // moment and puts the caret at the end.
  const [draft, setDraft] = useState<string | null>(null)
  return (
    <input
      type="search"
      maxLength={SEARCH_MAX_LENGTH}
      value={draft ?? value}
      onFocus={() => setDraft(value)}
      onBlur={() => setDraft(null)}
      onChange={(event) => {
        setDraft(event.target.value)
        onChange(event.target.value)
      }}
      placeholder="Search models…"
      aria-label="Search models"
      className={`w-full min-w-0 ${INPUT_CLASS}`}
    />
  )
}

/** A group in the rail: a heading that folds its choices away. */
function FilterGroup({
  label,
  count,
  defaultOpen = false,
  children,
}: {
  label: string
  /** How many of its choices are in force, shown beside the label. */
  count: number
  defaultOpen?: boolean
  children: ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen || count > 0)
  return (
    <div className="flex flex-col border-b border-border-subtle py-2 pl-(--page-gutter) pr-(--gutter) max-lg:last:border-b-0">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        className="flex min-h-11 w-full cursor-pointer items-center justify-between gap-2 text-left text-sm text-foreground lg:min-h-8"
      >
        <span className="flex items-center gap-2">
          {label}
          {count > 0 ? (
            <span className="text-mono-micro text-muted">{count}</span>
          ) : null}
        </span>
        <FiChevronDown
          aria-hidden="true"
          className={`h-4 w-4 shrink-0 text-subtle transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {/* The rail is what a phone opens from "Filters", so its rows carry the
          touch floor there and shrink back on a pointer. */}
      <div
        hidden={!open}
        className="flex flex-col gap-1.5 pb-2 [&_label]:min-h-11 [&_label]:items-center lg:[&_label]:min-h-8"
      >
        {children}
      </div>
    </div>
  )
}

function toggle(list: string[], value: string, isOn: boolean): string[] {
  return isOn
    ? [...new Set([...list, value])]
    : list.filter((entry) => entry !== value)
}

/** A one-of-many choice in the rail, labeled by the group it sits in. */
function RadioList({
  name,
  value,
  onChange,
  options,
}: {
  name: string
  value: string
  onChange: (value: string) => void
  options: { value: string; label: string }[]
}) {
  return (
    <RadioGroup
      label={name}
      hideLabel
      value={value}
      onChange={onChange}
      options={options}
    />
  )
}

function FilterRail({
  facets,
  filters,
  onChange,
}: {
  facets: CatalogFacets | undefined
  filters: CatalogFilters
  onChange: (next: CatalogFilters) => void
}) {
  const set = <K extends keyof CatalogFilters>(
    key: K,
    value: CatalogFilters[K],
  ) => onChange({ ...filters, [key]: value })
  const providers = providerOptions(facets?.providers ?? [])
  // Decided per list rather than per row: a rail where nothing resolves would
  // be a column of identical tiles, which says nothing and indents every label.
  const providersMarked = anyProviderMark(
    providers.map((option) => option.value),
  )
  const vendors = vendorOptions(facets?.vendors ?? [])
  const vendorsMarked = anyMakerMark(
    vendors.flatMap((option) => (option.markKey ? [option.markKey] : [])),
  )
  const types = modelTypeOptions(facets?.types ?? [])
  const locations = dataLocationOptions(
    facets?.data_locations,
    filters.dataLocations,
  )
  return (
    <div className="flex flex-col">
      {types.length > 0 ? (
        <FilterGroup
          label="Model kind"
          count={filters.types.length}
          defaultOpen
        >
          {types.map((option) => (
            <Checkbox
              key={option.value}
              isSelected={filters.types.includes(option.value)}
              onChange={(isOn) =>
                set("types", toggle(filters.types, option.value, isOn))
              }
            >
              {option.label}
            </Checkbox>
          ))}
        </FilterGroup>
      ) : null}
      <FilterGroup
        label="Input modalities"
        count={filters.inputModalities.length}
        defaultOpen
      >
        {MODALITIES.map((modality) => (
          <Checkbox
            key={modality}
            isSelected={filters.inputModalities.includes(modality)}
            onChange={(isOn) =>
              set(
                "inputModalities",
                toggle(filters.inputModalities, modality, isOn),
              )
            }
          >
            {MODALITY_LABELS[modality] ?? modality}
          </Checkbox>
        ))}
      </FilterGroup>
      <FilterGroup
        label="Output modalities"
        count={filters.outputModalities.length}
      >
        {MODALITIES.map((modality) => (
          <Checkbox
            key={modality}
            isSelected={filters.outputModalities.includes(modality)}
            onChange={(isOn) =>
              set(
                "outputModalities",
                toggle(filters.outputModalities, modality, isOn),
              )
            }
          >
            {MODALITY_LABELS[modality] ?? modality}
          </Checkbox>
        ))}
      </FilterGroup>
      <FilterGroup
        label="Context length"
        count={filters.minContext > 0 ? 1 : 0}
      >
        <RadioList
          name="Context length"
          value={String(filters.minContext)}
          onChange={(value) => set("minContext", Number(value) || 0)}
          options={CONTEXT_OPTIONS}
        />
      </FilterGroup>
      <FilterGroup label="Prompt pricing" count={filters.maxInput > 0 ? 1 : 0}>
        <RadioList
          name="Prompt pricing"
          value={String(filters.maxInput)}
          onChange={(value) => set("maxInput", Number(value) || 0)}
          options={PRICE_OPTIONS}
        />
      </FilterGroup>
      <FilterGroup label="Providers" count={filters.providers.length}>
        {providers.map((option) => (
          <Checkbox
            key={option.value}
            isSelected={filters.providers.includes(option.value)}
            onChange={(isOn) =>
              set("providers", toggle(filters.providers, option.value, isOn))
            }
          >
            {providersMarked ? (
              <span className="flex items-center gap-2">
                <ProviderMark providerId={option.value} label={option.label} />
                {option.label}
              </span>
            ) : (
              option.label
            )}
          </Checkbox>
        ))}
      </FilterGroup>
      <FilterGroup label="Model makers" count={filters.vendors.length}>
        {vendors.map((option) => (
          <Checkbox
            key={option.value || "unknown"}
            isSelected={filters.vendors.includes(option.value)}
            onChange={(isOn) =>
              set("vendors", toggle(filters.vendors, option.value, isOn))
            }
          >
            {vendorsMarked ? (
              <span className="flex items-center gap-2">
                {/* The unknown bucket is not a company, so it takes no mark and
                    no tile: an initial for "Unknown vendor" would name a vendor
                    called U. It keeps the slot, which is what holds the column. */}
                {option.markKey ? (
                  <MakerMark
                    vendorSlug={option.markKey}
                    label={option.label}
                    step={16}
                  />
                ) : (
                  <span aria-hidden="true" className="size-4 shrink-0" />
                )}
                {option.label}
              </span>
            ) : (
              option.label
            )}
          </Checkbox>
        ))}
      </FilterGroup>
      <FilterGroup label="Capabilities" count={filters.capabilities.length}>
        {CAPABILITY_FILTERS.map((entry) => (
          <Checkbox
            key={entry.value}
            isSelected={filters.capabilities.includes(entry.value)}
            onChange={(isOn) =>
              set(
                "capabilities",
                toggle(filters.capabilities, entry.value, isOn),
              )
            }
          >
            {entry.label}
          </Checkbox>
        ))}
      </FilterGroup>
      <FilterGroup label="Pricing" count={filters.pricing !== "all" ? 1 : 0}>
        <RadioList
          name="Pricing"
          value={filters.pricing}
          onChange={(value) => set("pricing", value)}
          options={PRICING_OPTIONS}
        />
      </FilterGroup>
      <FilterGroup
        label="Data retention"
        count={filters.zeroDataRetention ? 1 : 0}
      >
        <Checkbox
          isSelected={filters.zeroDataRetention}
          onChange={(isOn) => set("zeroDataRetention", isOn)}
        >
          Zero data retention only
        </Checkbox>
      </FilterGroup>
      {locations.length > 0 ? (
        <FilterGroup label="Data location" count={filters.dataLocations.length}>
          {locations.map((option) => (
            <Checkbox
              key={option.value}
              isSelected={filters.dataLocations.includes(option.value)}
              onChange={(isOn) =>
                set(
                  "dataLocations",
                  toggle(filters.dataLocations, option.value, isOn),
                )
              }
            >
              {option.label}
            </Checkbox>
          ))}
          {locations.some((option) => option.value === EU) ||
          locations.some((option) => option.value === GLOBAL) ? (
            <p className="text-caption">
              {[
                locations.some((option) => option.value === EU)
                  ? "European Union includes its member states."
                  : null,
                locations.some((option) => option.value === GLOBAL)
                  ? "Global matches only providers declared global."
                  : null,
              ]
                .filter(Boolean)
                .join(" ")}
            </p>
          ) : null}
        </FilterGroup>
      ) : null}
      <FilterGroup label="Source" count={filters.source !== "all" ? 1 : 0}>
        <RadioList
          name="Source"
          value={filters.source}
          onChange={(value) => set("source", value)}
          options={SOURCE_OPTIONS}
        />
      </FilterGroup>
      <FilterGroup
        label="Model age"
        count={filters.releasedWithinDays > 0 ? 1 : 0}
      >
        <RadioList
          name="Model age"
          value={String(filters.releasedWithinDays)}
          onChange={(value) => set("releasedWithinDays", Number(value) || 0)}
          options={RELEASE_OPTIONS}
        />
      </FilterGroup>
    </div>
  )
}

/** Whether any provider offering `model` is declared to keep no data. */
function hasZeroDataRetention(model: CatalogModelSummary): boolean {
  return (model.zero_data_retention_providers?.length ?? 0) > 0
}

/**
 * One fact on a card's last line, carrying the separator in front of it.
 *
 * The line wraps on a phone. Each fact owns the rule before it, the row is
 * pulled left by one separator's width, and the paragraph clips, so a fact
 * that opens a line has its separator cut off at the edge and every other one
 * keeps it in the gap.
 */
function Fact({ children }: { children: ReactNode }) {
  return (
    <span className="flex items-center before:w-[1.0625rem] before:shrink-0 before:text-center before:text-subtle before:content-['|'/'']">
      {children}
    </span>
  )
}

function ModelCard({
  model,
  publicView,
  openState,
  pickedLocations,
  isMuted = false,
}: {
  model: CatalogModelSummary
  publicView: boolean
  openState?: HistoryState
  /** The data locations the list is narrowed to, which lead the card's own. */
  pickedLocations: readonly string[]
  /** The workspace's filters leave no provider to call the model on. */
  isMuted?: boolean
}) {
  const hostedIn = hostedInLabel(model.data_locations, pickedLocations)
  const title = model.vendor ? `${model.vendor}: ${model.name}` : model.name
  const makerKey = makerKeyOf(model)
  const titleClass =
    "text-heading text-link group-hover:text-link-hover break-words"
  const providers =
    model.provider_count === 1
      ? "1 provider"
      : `${model.provider_count} providers`
  const content = (
    <>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
          <span className={titleClass}>{title}</span>
          {model.open_weights ? <Badge tone="muted">Open weights</Badge> : null}
          {hasZeroDataRetention(model) ? (
            <Badge tone="muted">Zero data retention</Badge>
          ) : null}
          {model.deprecated ? <Badge tone="warn">Deprecated</Badge> : null}
        </div>
        <span className="shrink-0 text-caption">{providers}</span>
      </div>
      {model.description ? (
        <p className="line-clamp-2 text-sm text-muted">{model.description}</p>
      ) : null}
      <p className="overflow-hidden text-caption">
        <span className="-ml-[1.0625rem] flex flex-wrap items-center gap-y-1">
          <Fact>
            <span className="flex items-center gap-1.5">
              {makerKey ? (
                <MakerMark vendorSlug={makerKey} label={model.vendor ?? ""} />
              ) : null}
              by {model.vendor ?? "unknown vendor"}
            </span>
          </Fact>
          {model.type ? <Fact>{MODEL_TYPE_LABELS[model.type]}</Fact> : null}
          {model.release_date ? (
            <Fact>{formatReleaseDate(model.release_date)}</Fact>
          ) : null}
          {model.context_window != null ? (
            <Fact>{formatContext(model.context_window)} context</Fact>
          ) : null}
          {listedPrices(model).map((price) => (
            <Fact key={price}>
              <span className="tabular-nums">{price}</span>
            </Fact>
          ))}
          {hostedIn ? <Fact>{hostedIn}</Fact> : null}
        </span>
      </p>
    </>
  )
  const cardClass = `group flex flex-col gap-2 py-4 pl-(--gutter) pr-(--page-gutter) transition-colors duration-150 ease-out hover:bg-surface-alt motion-reduce:transition-none ${isMuted ? FILTERED_INK : ""}`
  return (
    <article>
      {publicView ? (
        <a
          href={publicCatalogHref(model.id)}
          onClick={followInAppLink}
          aria-label={title}
          className={cardClass}
        >
          {content}
        </a>
      ) : (
        <Link
          to="/models/$"
          params={{ _splat: model.id }}
          state={openState}
          aria-label={title}
          className={cardClass}
        >
          {content}
        </Link>
      )}
    </article>
  )
}

/** How many providers a filtered row's caption names before "+N more". */
const CAPTION_PROVIDERS = 2

const tableColumns = (
  pickedLocations: readonly string[],
  /** Name each row's providers rather than count them, while filters narrow them. */
  namesProviders: boolean,
): DataTableColumn<CatalogModelSummary>[] => [
  {
    id: "name",
    header: "Model",
    isRowHeader: true,
    allowsSorting: true,
    cell: (row) => {
      const makerKey = makerKeyOf(row)
      const hostedIn = hostedInLabel(row.data_locations, pickedLocations)
      return (
        <div className="flex min-w-0 flex-col">
          <span className="text-body break-words">{row.name}</span>
          <span className="flex items-center gap-1.5 text-caption">
            {/* No slot held when the maker is unknown: the sub-line is prose on
              one row of a table whose other rows carry a mark, and an empty box
              in front of "Unknown vendor" reads as a mark that failed to load. */}
            {makerKey === undefined ? null : (
              <MakerMark vendorSlug={makerKey} label={row.vendor ?? ""} />
            )}
            <span>
              {row.vendor ?? "Unknown vendor"} ·{" "}
              {row.type ? `${MODEL_TYPE_LABELS[row.type]} · ` : ""}
              {namesProviders && row.providers.length > 0
                ? clippedList(
                    row.providers.map(providerDisplayName),
                    CAPTION_PROVIDERS,
                  )
                : countOf(row.provider_count, "provider")}
              {hasZeroDataRetention(row) ? " · Zero data retention" : ""}
              {hostedIn ? ` · ${hostedIn}` : ""}
            </span>
          </span>
        </div>
      )
    },
  },
  {
    id: "context",
    header: "Context",
    align: "end",
    allowsSorting: true,
    cell: (row) => (
      <span className="text-mono-caption">
        {formatContext(row.context_window)}
      </span>
    ),
  },
  {
    id: "released",
    header: "Released",
    align: "end",
    allowsSorting: true,
    cell: (row) => (
      <span className="text-mono-caption">
        {formatReleaseDate(row.release_date)}
      </span>
    ),
  },
  {
    id: "input",
    header: "Input",
    align: "end",
    allowsSorting: true,
    cell: (row) => (
      <span className="text-mono-caption">{listedRate(row, "input")}</span>
    ),
  },
  {
    id: "output",
    header: "Output",
    align: "end",
    allowsSorting: true,
    cell: (row) => (
      <span className="text-mono-caption">{listedRate(row, "output")}</span>
    ),
  },
]

const CATALOG_VIEWS = ["list", "table"] as const
type CatalogView = (typeof CATALOG_VIEWS)[number]

const VIEW_OPTIONS = [
  { value: "list", label: "List" },
  { value: "table", label: "Table" },
] as const satisfies { value: CatalogView; label: string }[]

function isCatalogView(value: string | null): value is CatalogView {
  return (CATALOG_VIEWS as readonly string[]).includes(value ?? "")
}

// Hoisted beside the columns: DataTable caches its rendered rows on these two,
// and an inline arrow would rebuild every row on each render.
const rowKey = (row: CatalogModelSummary) => row.id
const mutedRow = () => FILTERED_INK

const VIEW_STORAGE_KEY = "otari.dashboard.modelsView"

export function readStoredView(): CatalogView {
  if (typeof window === "undefined") return "list"
  try {
    const stored = window.localStorage.getItem(VIEW_STORAGE_KEY)
    return isCatalogView(stored) ? stored : "list"
  } catch {
    // Private-mode Safari and a disabled-storage policy both throw. The list is
    // the view a first visit gets, so it is what a blocked read falls back to.
    return "list"
  }
}

/** The banner where the organization's lists are not spelled out. */
function hiddenSummary(
  hidden: number,
  isNarrowed: boolean,
  hasOrganizationFilters: boolean,
): string {
  const count = countOf(hidden, "model")
  if (!isNarrowed) {
    return `Your organization's provider filters hide ${count}.`
  }
  return hasOrganizationFilters
    ? `Your organization's and this workspace's provider filters hide ${count}.`
    : `This workspace's provider filters hide ${count}.`
}

export function ModelCatalogView({
  list,
  onListChange,
  onOpen,
  openState,
  publicView = false,
}: {
  list: CatalogListState
  onListChange: (next: CatalogListState) => void
  /** Where a pressed card goes. */
  onOpen: (modelId: string) => void
  /** History state a card's link carries to the model's page. */
  openState?: HistoryState
  /**
   * Ahead of a session: no organization to price for, and plain anchors
   * because there is no router to link through.
   */
  publicView?: boolean
}) {
  const { filters, sort, tableSort, page, pageSize } = list
  const update = (changes: Partial<CatalogListState>) =>
    onListChange({ ...list, ...changes })
  const [view, setView] = useState<CatalogView>(readStoredView)
  // `Segmented` hands back a plain string, so the union is re-established here,
  // on the same default a stored value nobody recognizes falls to.
  const changeView = (next: string) => {
    const chosen = isCatalogView(next) ? next : "list"
    setView(chosen)
    update({ page: 0 })
    try {
      window.localStorage.setItem(VIEW_STORAGE_KEY, chosen)
    } catch {
      // Keep the control usable when browser storage is unavailable.
    }
  }
  const [railOpen, setRailOpen] = useState(false)

  const sortChoice =
    SORT_OPTIONS.find((option) => option.value === sort) ?? SORT_OPTIONS[0]
  const ordering = view === "table" ? tableSort : sortChoice
  const search = useDebounced(filters.query, 200)
  // What the selected workspace may call, its own disabled providers and model
  // lists applied, rather than everything the organization reaches. Held until
  // the selection is known, so the page never shows the wider list first.
  const workspace = useSelectedWorkspace()
  const workspaceId = publicView ? undefined : workspace.selected?.workspace_id
  const showHidden = list.showHidden && workspaceId !== undefined
  const catalog = useCatalog(
    {
      ...catalogRequest(
        { ...filters, query: search },
        ordering.column,
        ordering.direction,
        page,
        pageSize,
      ),
      workspace_id: workspace.selected?.workspace_id,
      ...(showHidden ? { provider_filters: "hidden" as const } : {}),
    },
    workspace.isSettled,
  )
  const organization = useOrganizationContext(!publicView)
  const orgFilters = useOrganizationProviderFilters(
    !publicView && canManage(organization.data),
  )
  const providerFilters = storedFilters(orgFilters.data)
  const hiddenCount = catalog.data?.hidden_by_provider_filters ?? 0
  const workspaceFilters = useWorkspaceProviderFilters(workspaceId ?? null)
  const isNarrowed = hasFilters(storedFilters(workspaceFilters.data))
  const allowedBy = isNarrowed
    ? "provider allowed in this workspace"
    : "provider your organization allows"
  const isFiltered =
    hasFilters(providerFilters) || isNarrowed || hiddenCount > 0
  // The catalog leaves out what the filters hide, so the names come from the
  // preview the filter dialog reads, which lists every provider and maker.
  const filterNames = useProviderFilterPreview(
    filterPayload(restrictionMode(providerFilters), providerFilters),
    workspaceId !== undefined && hasFilters(providerFilters),
  ).data
  const vendorLabel = (name: string) =>
    filterNames?.vendors.find(
      (option) => option.name.toLowerCase() === name.toLowerCase(),
    )?.name ?? name
  const providerLabel = (name: string) =>
    labelOf(filterOptions(filterNames, "providers", []), "providers", name)
  // DataTable caches each rendered row on its columns, and a URL re-parse
  // hands over a new array of the same picks, so the columns are keyed on the
  // picks' values.
  const pickedKey = filters.dataLocations.join(",")
  const columns = useMemo(
    () =>
      tableColumns(pickedKey === "" ? [] : pickedKey.split(","), isFiltered),
    [pickedKey, isFiltered],
  )
  const pageRows = catalog.data?.models ?? []
  // Whether the rows on show are the hidden ones. A list held over while the
  // next one loads keeps the look of the request it answered.
  const isSettled = catalog.data !== undefined && !catalog.isPlaceholderData
  const [settledHidden, setSettledHidden] = useState(showHidden)
  if (isSettled && settledHidden !== showHidden) setSettledHidden(showHidden)
  const rowsHidden = isSettled ? showHidden : settledHidden
  const count = catalog.data?.count ?? 0
  const facets = catalog.data?.facets ?? undefined
  const totalCount = facets?.total_count ?? count
  const providerCount = facets?.providers.length
  const emptyText =
    totalCount > 0
      ? "No models match these filters."
      : showHidden
        ? "No models are hidden."
        : hiddenCount > 0
          ? "Provider access hides every model here. Choose Show hidden to see them."
          : "No models yet. Configure a provider, or price a model on Providers."

  const clampPage = useEffectEvent((lastPage: number) =>
    update({ page: lastPage }),
  )
  useEffect(() => {
    if (!catalog.data || catalog.isPlaceholderData) return
    const lastPage = Math.max(0, Math.ceil(catalog.data.count / pageSize) - 1)
    if (page > lastPage) clampPage(lastPage)
  }, [catalog.data, catalog.isPlaceholderData, page, pageSize])
  const activeCount = activeFilterCount(filters)

  const updateFilters = (next: CatalogFilters) =>
    update({ filters: next, page: 0 })

  const sortDescriptor: SortDescriptor = {
    column: tableSort.column,
    direction: tableSort.direction === "asc" ? "ascending" : "descending",
  }
  const onSortChange = (descriptor: SortDescriptor) =>
    update({
      tableSort: {
        column: String(descriptor.column) as CatalogSortColumn,
        direction: descriptor.direction === "ascending" ? "asc" : "desc",
      },
      page: 0,
    })

  return (
    <PageStack>
      <header className="otari-page-intro flex flex-col gap-1 pb-4 md:pb-6">
        <div className="flex items-baseline justify-between gap-3">
          <h1 className="text-display">Models</h1>
          {/* Always mounted, so a refetch changes its text and never the
              height of anything around it. */}
          <p role="status" className="shrink-0 whitespace-nowrap text-caption">
            {catalog.isFetching && catalog.data ? "Updating models…" : ""}
          </p>
        </div>
        {/* Only the public catalog says what it holds: a signed-in page opens
            with its title alone. */}
        {publicView ? (
          <p className="max-w-[38.75rem] text-sm text-muted">
            {catalog.data ? (
              <>
                {formatNumber(totalCount)}{" "}
                {totalCount === 1 ? "model" : "models"}
                {providerCount !== undefined ? (
                  <>
                    {" "}
                    across {formatNumber(providerCount)}{" "}
                    {providerCount === 1 ? "provider" : "providers"}
                  </>
                ) : null}
                . Prices start from the cheapest offering.
              </>
            ) : (
              "Every model available, grouped by model, with each provider's offering and price."
            )}
          </p>
        ) : null}
      </header>

      <ErrorBanner error={catalog.error} />
      {workspaceId !== undefined &&
      (hasFilters(providerFilters) || hiddenCount > 0) ? (
        <InfoBanner>
          {hasFilters(providerFilters)
            ? `${filtersSummary(
                providerFilters,
                hiddenCount,
                vendorLabel,
                providerLabel,
              )}${isNarrowed ? " This workspace's filters apply too." : ""}`
            : hiddenSummary(
                hiddenCount,
                isNarrowed,
                hasFilters(storedFilters(workspaceFilters.data?.organization)),
              )}{" "}
          <ChangeFiltersLink
            workspaceId={
              isNarrowed && !hasFilters(providerFilters)
                ? workspaceId
                : undefined
            }
          />
        </InfoBanner>
      ) : null}

      <div className="otari-section otari-bleed flex flex-col lg:grid [--page-gutter:var(--gutter)] lg:grid-cols-[calc(14rem+var(--gutter)+1.5rem)_minmax(0,1fr)]">
        <aside
          aria-label="Filters"
          className={`${railOpen ? "flex" : "hidden"} otari-column flex-col lg:flex`}
        >
          <div className="flex min-h-14 items-center justify-between pl-(--page-gutter) pr-(--gutter)">
            <span className="text-overline">Filters</span>
            {activeCount > 0 ? (
              <Button
                size="sm"
                variant="ghost"
                onPress={() => updateFilters(EMPTY_FILTERS)}
              >
                Clear
              </Button>
            ) : null}
          </div>
          <FilterRail
            facets={facets}
            filters={filters}
            onChange={updateFilters}
          />
        </aside>

        <div
          className={`otari-column flex min-w-0 flex-col border-border lg:border-l ${railOpen ? "border-t lg:border-t-0" : ""}`}
          aria-busy={catalog.isFetching}
        >
          <div className="otari-toolbar flex flex-wrap items-center gap-2 py-3 pl-(--gutter) pr-(--page-gutter)">
            {/* The search takes the first line to itself on a phone, so the
                view controls share the second in either view. */}
            <div className="min-w-[12rem] flex-1 max-sm:basis-full">
              <SearchInput
                value={filters.query}
                onChange={(query) => updateFilters({ ...filters, query })}
              />
            </div>
            {view === "list" ? (
              <FilterSelect
                ariaLabel="Sort models"
                value={sort}
                onChange={(value) => update({ sort: value, page: 0 })}
                options={SORT_OPTIONS.map(({ value, label }) => ({
                  value,
                  label,
                }))}
              />
            ) : null}
            <Segmented
              label="View"
              options={VIEW_OPTIONS}
              value={view}
              onChange={changeView}
            />
            <Button
              size="sm"
              variant="ghost"
              className="lg:hidden"
              aria-expanded={railOpen}
              onPress={() => setRailOpen((prev) => !prev)}
            >
              {railOpen
                ? "Hide filters"
                : activeCount > 0
                  ? `Filters (${activeCount})`
                  : "Filters"}
            </Button>
          </div>

          {catalog.isPending && !catalog.data ? (
            // The empty catalog's height, the least the list takes once it
            // lands, so the pager under it moves no further than the list does.
            <Collection>
              <div className="flex min-h-[12rem] flex-col justify-center">
                <PageLoading label="Loading models…" />
              </div>
            </Collection>
          ) : catalog.isError && !catalog.data ? (
            // The banner above says what went wrong; without this the list
            // falls through to "No models yet", which reads as an empty
            // deployment rather than a load that failed.
            <Collection>
              <EmptyMessage minHeightClass="min-h-[12rem]">
                The catalog could not be loaded.
              </EmptyMessage>
            </Collection>
          ) : view === "table" ? (
            <TableScrollFrame className="otari-models-table [--gutter-end:var(--page-gutter)]">
              <DataTable
                ariaLabel="Models"
                columns={columns}
                rows={pageRows}
                getRowKey={rowKey}
                sortDescriptor={sortDescriptor}
                onSortChange={onSortChange}
                onRowAction={onOpen}
                rowClassName={rowsHidden ? mutedRow : undefined}
                emptyContent={<EmptyMessage>{emptyText}</EmptyMessage>}
              />
            </TableScrollFrame>
          ) : pageRows.length === 0 ? (
            <Collection>
              <EmptyMessage minHeightClass="min-h-[12rem]">
                {emptyText}
              </EmptyMessage>
            </Collection>
          ) : (
            <Collection as="ul" label="Models">
              {pageRows.map((model) => (
                <li key={model.id}>
                  <ModelCard
                    model={model}
                    publicView={publicView}
                    openState={openState}
                    pickedLocations={filters.dataLocations}
                    isMuted={rowsHidden}
                  />
                </li>
              ))}
            </Collection>
          )}
          {workspaceId !== undefined && (hiddenCount > 0 || showHidden) ? (
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 py-3 text-sm text-muted pl-(--gutter) pr-(--page-gutter)">
              <p role="status">
                {showHidden
                  ? `Showing the ${countOf(hiddenCount, "model")} no ${allowedBy} serves. Their prices are every provider's.`
                  : `${countOf(hiddenCount, "model")} ${hiddenCount === 1 ? "has" : "have"} no ${allowedBy}.`}
              </p>
              <Button
                size="sm"
                variant="ghost"
                onPress={() => update({ showHidden: !showHidden, page: 0 })}
              >
                {showHidden ? "Show allowed" : "Show hidden"}
              </Button>
            </div>
          ) : null}
          <div className="py-3 pl-(--gutter) pr-(--page-gutter)">
            <TablePagination
              page={page}
              pageSize={pageSize}
              total={count}
              rowsOnPage={pageRows.length}
              onPageChange={(next) => update({ page: next })}
              onPageSizeChange={(size) => update({ pageSize: size, page: 0 })}
            />
          </div>
        </div>
      </div>
    </PageStack>
  )
}

/** The catalog on the router: a pressed card navigates to the model's page. */
export function ModelCatalogPage() {
  const navigate = useNavigate()
  const router = useRouter()
  // The list lives in the URL, so Back and a model page's link back return to
  // it as it was left.
  const url = useUrlState(CATALOG_URL_DEFAULTS)
  const list = catalogListFromUrl(url)
  const openState = { catalogSearch: useSearch({ strict: false }) }
  return (
    <ModelCatalogView
      list={list}
      onListChange={(next) =>
        url.patch(
          catalogUrlChanges(
            list,
            next,
            router.latestLocation.search as DashboardSearch,
          ),
        )
      }
      openState={openState}
      onOpen={(id) => {
        void navigate({
          to: "/models/$",
          params: { _splat: id },
          state: openState,
        })
      }}
    />
  )
}
