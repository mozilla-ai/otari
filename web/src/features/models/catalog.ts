import type {
  CatalogCapabilities,
  CatalogModelSummary,
  CatalogOffering,
  CatalogQueryParams,
  CatalogVendorFacet,
} from "@/client"
import { PAGE_SIZE_OPTIONS } from "@/design-system/data/TablePagination"
import {
  admitsLocation,
  DATA_LOCATION_OPTIONS,
  type DataLocationOption,
  dataLocationLabel,
  EU,
  EU_MEMBER_STATES,
} from "@/features/hostedProviders/dataLocations"
import { formatPricedRate, pricingUnitOf } from "@/features/models/pricingUnit"
import { formatRate } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import type { DashboardSearch } from "@/shared/helpers/search"
import type { UrlState } from "@/shared/helpers/urlState"

// What the list can be narrowed by, and how a row is sorted. Pure, so the page
// stays a composition and these can be pinned on their own.

export const CATALOG_VIEWS = ["list", "table"] as const
export type CatalogView = (typeof CATALOG_VIEWS)[number]

export const CATALOG_VIEW_OPTIONS = [
  { value: "list", label: "List" },
  { value: "table", label: "Table" },
] as const satisfies { value: CatalogView; label: string }[]

export function isCatalogView(value: string | null): value is CatalogView {
  return (CATALOG_VIEWS as readonly string[]).includes(value ?? "")
}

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

/** Keeps the chosen view for the next visit; storage may be unavailable. */
export function storeCatalogView(view: CatalogView): void {
  try {
    window.localStorage.setItem(VIEW_STORAGE_KEY, view)
  } catch {
    // Keep the control usable when browser storage is unavailable.
  }
}

export const MODALITY_LABELS: Record<string, string> = {
  text: "Text",
  image: "Image",
  audio: "Audio",
  video: "Video",
  pdf: "PDF",
}

export const CAPABILITY_LABELS: {
  key: keyof CatalogCapabilities
  label: string
  description: string
}[] = [
  {
    key: "reasoning",
    label: "Reasoning",
    description: "Thinks step by step before it answers.",
  },
  {
    key: "tool_call",
    label: "Tool calling",
    description: "Can call the functions you pass in the request.",
  },
  {
    key: "structured_output",
    label: "Structured output",
    description: "Can be held to a JSON schema you provide.",
  },
  {
    key: "attachment",
    label: "Attachments",
    description: "Accepts files and images in the request.",
  },
  {
    key: "temperature",
    label: "Temperature",
    description: "Accepts a temperature, to tune how varied answers are.",
  },
]

// The server evaluates these flags against each model, independently of its providers.
export const CAPABILITY_FILTERS: {
  value: string
  label: string
}[] = [
  {
    value: "tool_call",
    label: "Tool calling",
  },
  {
    value: "reasoning",
    label: "Reasoning",
  },
  {
    value: "structured_output",
    label: "Structured output",
  },
  {
    value: "attachment",
    label: "Attachments",
  },
  {
    value: "open_weights",
    label: "Open weights",
  },
]

export type ModelType = NonNullable<CatalogModelSummary["type"]>

/** What each kind of model is called in the rail and on a row. */
export const MODEL_TYPE_LABELS: Readonly<Record<ModelType, string>> = {
  chat: "Chat",
  embedding: "Embeddings",
  image: "Image generation",
  speech: "Speech",
  transcription: "Transcription",
  rerank: "Rerank",
  moderation: "Moderation",
  video: "Video",
  decision: "Decision",
  realtime: "Realtime",
  other: "Other",
}

const MODEL_TYPES = Object.keys(MODEL_TYPE_LABELS)

/** The server's kind choices, named for display. */
export function modelTypeOptions(types: readonly ModelType[]) {
  return types.map((type) => ({ value: type, label: MODEL_TYPE_LABELS[type] }))
}

/** The modalities the rail offers, in the order they are listed. */
export const MODALITIES = ["text", "image", "pdf", "audio", "video"]

export const CONTEXT_OPTIONS = [
  { value: "0", label: "Any context" },
  { value: "32000", label: "≥ 32K" },
  { value: "128000", label: "≥ 128K" },
  { value: "200000", label: "≥ 200K" },
  { value: "1000000", label: "≥ 1M" },
]

// Which price list a model's offerings draw on. "custom" is a rate somebody
// here set, the deployment's or the organization's; "default" is models.dev.
export const PRICING_OPTIONS = [
  { value: "all", label: "Any pricing" },
  { value: "custom", label: "Custom price" },
  { value: "default", label: "Default price" },
  { value: "priced", label: "Priced" },
  { value: "unpriced", label: "Unpriced" },
]

export const SOURCE_OPTIONS = [
  { value: "all", label: "Any source" },
  { value: "discovered", label: "Discovered" },
  { value: "custom", label: "Custom (not discovered)" },
]

/** A ceiling on the cheapest offering's input rate, in $ per million. */
export const PRICE_OPTIONS = [
  { value: "0", label: "Any price" },
  { value: "1", label: "≤ $1 / 1M in" },
  { value: "3", label: "≤ $3 / 1M in" },
  { value: "10", label: "≤ $10 / 1M in" },
  { value: "30", label: "≤ $30 / 1M in" },
]

// Newness windows in days back from today. A model with no known release
// date is excluded once a window is active.
export const RELEASE_OPTIONS = [
  { value: "0", label: "Any release date" },
  { value: "365", label: "Past year" },
  { value: "730", label: "Past 2 years" },
  { value: "1095", label: "Past 3 years" },
]

export interface CatalogFilters {
  query: string
  inputModalities: string[]
  outputModalities: string[]
  /** Provider instances; empty for any. The Providers page links here with one. */
  providers: string[]
  vendors: string[]
  /** Kinds of model (`ModelType`); empty for any, and a model of any one picked matches. */
  types: string[]
  /** Values of `CAPABILITY_FILTERS`; every one picked must hold. */
  capabilities: string[]
  minContext: number
  /** A ceiling on the cheapest input rate; 0 for none. */
  maxInput: number
  pricing: string
  source: string
  /** Only models a provider declared to keep no prompt or completion data offers. */
  zeroDataRetention: boolean
  /** Data locations (`DATA_LOCATION_OPTIONS` values); empty for any, and a model hosted at any one picked matches. */
  dataLocations: string[]
  /** Days back from `now` a release must fall within; 0 for any. */
  releasedWithinDays: number
}

export const EMPTY_FILTERS: CatalogFilters = {
  query: "",
  inputModalities: [],
  outputModalities: [],
  providers: [],
  vendors: [],
  types: [],
  capabilities: [],
  minContext: 0,
  maxInput: 0,
  pricing: "all",
  source: "all",
  zeroDataRetention: false,
  dataLocations: [],
  releasedWithinDays: 0,
}

/** How many narrowing choices are in force, for the rail's toggle to say so. */
export function activeFilterCount(filters: CatalogFilters): number {
  return (
    filters.inputModalities.length +
    filters.outputModalities.length +
    filters.providers.length +
    filters.vendors.length +
    filters.types.length +
    filters.capabilities.length +
    (filters.minContext > 0 ? 1 : 0) +
    (filters.maxInput > 0 ? 1 : 0) +
    (filters.pricing !== "all" ? 1 : 0) +
    (filters.source !== "all" ? 1 : 0) +
    (filters.zeroDataRetention ? 1 : 0) +
    filters.dataLocations.length +
    (filters.releasedWithinDays > 0 ? 1 : 0)
  )
}

export type CatalogSortColumn =
  | "name"
  | "released"
  | "input"
  | "output"
  | "context"
  | "providers"

/** The sort menu's choices, each a column and a direction. */
export const SORT_OPTIONS: {
  value: string
  label: string
  column: CatalogSortColumn
  direction: "asc" | "desc"
}[] = [
  { value: "newest", label: "Newest", column: "released", direction: "desc" },
  { value: "name", label: "Name", column: "name", direction: "asc" },
  {
    value: "price-asc",
    label: "Price: low to high",
    column: "input",
    direction: "asc",
  },
  {
    value: "price-desc",
    label: "Price: high to low",
    column: "input",
    direction: "desc",
  },
  {
    value: "context",
    label: "Context: high to low",
    column: "context",
    direction: "desc",
  },
  {
    value: "providers",
    label: "Most providers",
    column: "providers",
    direction: "desc",
  },
]

/** The API's limit on the search term, which a hand-edited URL can exceed. */
export const SEARCH_MAX_LENGTH = 200

const SORT_COLUMNS: readonly CatalogSortColumn[] = [
  "name",
  "released",
  "input",
  "output",
  "context",
  "providers",
]

/** What the list shows: its filters, both sorts and its page. */
export interface CatalogListState {
  filters: CatalogFilters
  /** A `SORT_OPTIONS` value, for the list view. */
  sort: string
  /** The table view's sort, which its headers set. */
  tableSort: { column: CatalogSortColumn; direction: "asc" | "desc" }
  page: number
  pageSize: number
  /** List only the models the workspace's provider filters hide. */
  showHidden: boolean
}

export const EMPTY_CATALOG_LIST: CatalogListState = {
  filters: EMPTY_FILTERS,
  sort: "newest",
  tableSort: { column: "name", direction: "asc" },
  page: 0,
  pageSize: PAGE_SIZE_OPTIONS[0],
  showHidden: false,
}

/**
 * The list's URL params and their defaults, for `useUrlState`. The Providers
 * page links here with `provider`.
 */
export const CATALOG_URL_DEFAULTS = {
  q: "",
  input: "",
  output: "",
  provider: "",
  vendor: "",
  type: "",
  capability: "",
  context: "0",
  max_input: "0",
  pricing: "all",
  source: "all",
  zdr: "",
  data_location: "",
  released: "0",
  sort: "newest",
  column: "name",
  order: "asc",
  page: "0",
  size: String(PAGE_SIZE_OPTIONS[0]),
  hidden: "",
}

export type CatalogUrlKey = keyof typeof CATALOG_URL_DEFAULTS

// The unknown vendor's facet value is "", which `useUrlState` would drop as a
// cleared filter.
const UNKNOWN_VENDOR_PARAM = "-"

/** A data location as the URL may spell it by hand: `de` and ` de ` are `DE`. */
const dataLocationParam = (value: string) => value.trim().toUpperCase()

/**
 * The list read off its URL. A value the rail does not offer (a hand-edited
 * URL) falls back to the default, so it never reaches the API as a filter it
 * refuses.
 */
export function catalogListFromUrl(
  url: Pick<UrlState<CatalogUrlKey>, "get" | "getAll" | "getNumber">,
): CatalogListState {
  const offered = (options: { value: string }[], key: CatalogUrlKey) => {
    const value = url.get(key)
    return options.some((option) => option.value === value)
      ? value
      : CATALOG_URL_DEFAULTS[key]
  }
  const known = (values: readonly string[]) => (value: string) =>
    values.includes(value)
  const column = url.get("column")
  const size = url.getNumber("size")
  return {
    filters: {
      query: url.get("q"),
      inputModalities: url.getAll("input").filter(known(MODALITIES)),
      outputModalities: url.getAll("output").filter(known(MODALITIES)),
      providers: url.getAll("provider"),
      vendors: url
        .getAll("vendor")
        .map((value) => (value === UNKNOWN_VENDOR_PARAM ? "" : value)),
      types: url.getAll("type").filter(known(MODEL_TYPES)),
      capabilities: url
        .getAll("capability")
        .filter(known(CAPABILITY_FILTERS.map((filter) => filter.value))),
      minContext: Number(offered(CONTEXT_OPTIONS, "context")),
      maxInput: Number(offered(PRICE_OPTIONS, "max_input")),
      pricing: offered(PRICING_OPTIONS, "pricing"),
      source: offered(SOURCE_OPTIONS, "source"),
      zeroDataRetention: url.get("zdr") === "1",
      dataLocations: url
        .getAll("data_location")
        .map(dataLocationParam)
        .filter(known(DATA_LOCATION_OPTIONS.map((option) => option.value))),
      releasedWithinDays: Number(offered(RELEASE_OPTIONS, "released")),
    },
    sort: offered(SORT_OPTIONS, "sort"),
    tableSort: {
      column: SORT_COLUMNS.find((known) => known === column) ?? "name",
      direction: url.get("order") === "desc" ? "desc" : "asc",
    },
    page: Math.max(0, url.getNumber("page")),
    pageSize: PAGE_SIZE_OPTIONS.includes(size) ? size : PAGE_SIZE_OPTIONS[0],
    showHidden: url.get("hidden") === "1",
  }
}

/**
 * The URL params a change from `seen` to `next` sets, on top of `latest`, the
 * URL as it stands. A change is built from the list as last rendered, which can
 * lag the URL while the router commits, so only the params that changed are
 * written, and a repeated one gains and loses just the values this change
 * added or removed rather than being replaced by a stale set.
 */
export function catalogUrlChanges(
  seen: CatalogListState,
  next: CatalogListState,
  latest: DashboardSearch,
): Partial<Record<CatalogUrlKey, string | number | string[]>> {
  const before = catalogListToUrl(seen)
  const after = catalogListToUrl(next)
  const changes: Partial<Record<CatalogUrlKey, string | number | string[]>> = {}
  for (const key of Object.keys(after) as CatalogUrlKey[]) {
    const was = before[key]
    const now = after[key]
    if (JSON.stringify(was) === JSON.stringify(now)) continue
    if (!Array.isArray(was) || !Array.isArray(now)) {
      changes[key] = now
      continue
    }
    // Read as the parse reads it, or a hand-typed `de` would look like a change nobody made to `DE`.
    const current = [latest[key] ?? []]
      .flat()
      .filter(Boolean)
      .map((value) =>
        key === "data_location" ? dataLocationParam(value) : value,
      )
    changes[key] = [
      ...current.filter((value) => now.includes(value) || !was.includes(value)),
      ...now.filter(
        (value) => !was.includes(value) && !current.includes(value),
      ),
    ]
  }
  return changes
}

/** The URL params that set `list`, for `UrlState.patch`. */
export function catalogListToUrl(
  list: CatalogListState,
): Record<CatalogUrlKey, string | number | string[]> {
  const { filters } = list
  return {
    q: filters.query,
    input: filters.inputModalities,
    output: filters.outputModalities,
    provider: filters.providers,
    vendor: filters.vendors.map((value) => value || UNKNOWN_VENDOR_PARAM),
    type: filters.types,
    capability: filters.capabilities,
    context: filters.minContext,
    max_input: filters.maxInput,
    pricing: filters.pricing,
    source: filters.source,
    zdr: filters.zeroDataRetention ? "1" : "",
    data_location: filters.dataLocations,
    released: filters.releasedWithinDays,
    sort: list.sort,
    column: list.tableSort.column,
    order: list.tableSort.direction,
    page: list.page,
    size: list.pageSize,
    hidden: list.showHidden ? "1" : "",
  }
}

/**
 * The vendor slug a row's catalog id carries, or `undefined` when it carries
 * none.
 *
 * The gateway builds a model's id as `vendor_slug(vendor)/slug` and as the bare
 * slug where no vendor could be named (`model_identity.CatalogIdentity`), so the
 * prefix already is the normalized vendor and reading it off is what keeps a
 * second copy of those rules out of this codebase. Both halves are required:
 * `vendor` says a prefix was added, the separator says one is there to take.
 *
 * The prefix cannot contradict the vendor, which is what makes reading it safe:
 * `id` is a property computed from `vendor` on the one identity, and the
 * response sets both fields from that object. A row whose prefix named a
 * different company would not be a mark keyed wrong, it would be a response the
 * gateway cannot produce.
 */
export function makerKeyOf(
  model: Pick<CatalogModelSummary, "id" | "vendor">,
): string | undefined {
  if (!model.vendor) return undefined
  const separator = model.id.indexOf("/")
  return separator > 0 ? model.id.slice(0, separator) : undefined
}

/** The server's complete vendor choices, with their catalog identity slugs. */
export function vendorOptions(facets: CatalogVendorFacet[]) {
  return facets
    .map((facet) => ({
      value: facet.value,
      label: facet.value || "Unknown vendor",
      markKey: facet.vendor_slug ?? undefined,
    }))
    .sort((a, b) => a.label.localeCompare(b.label))
}

/** The server's complete provider choices, named for display. */
export function providerOptions(providers: string[]) {
  return providers
    .map((provider) => ({
      value: provider,
      label: providerDisplayName(provider),
    }))
    .sort((a, b) => a.label.localeCompare(b.label))
}

/**
 * The rail's data-location choices: the locations the catalog has, plus
 * European Union whenever a member state (or the union itself) is among them,
 * since picking it matches those, plus anything already picked so a stale
 * pick can still be cleared. Global first, then the union, then countries by
 * name.
 */
export function dataLocationOptions(
  facet: readonly string[] | undefined,
  selected: readonly string[],
): DataLocationOption[] {
  const present = new Set([...(facet ?? []), ...selected])
  if ([...present].some((code) => code === EU || EU_MEMBER_STATES.has(code))) {
    present.add(EU)
  }
  return DATA_LOCATION_OPTIONS.filter((option) => present.has(option.value))
}

/** How many locations a card names before it says "+N more". */
const HOSTED_IN_LISTED = 3

/**
 * Where a model's hosted providers keep data, as a card prints it: "Hosted in
 * Germany, United States", or the first three and a count. Ordered as the
 * rail is, except that the locations a location filter picked lead. Null where
 * the model has none declared.
 */
export function hostedInLabel(
  locations: readonly string[] | undefined,
  selected: readonly string[],
): string | null {
  if (!locations || locations.length === 0) return null
  const rank = new Map(
    DATA_LOCATION_OPTIONS.map((option, index) => [option.value, index]),
  )
  const order = (code: string) => rank.get(code) ?? DATA_LOCATION_OPTIONS.length
  const matches = (code: string) =>
    selected.length > 0 && admitsLocation(selected, code) ? 0 : 1
  const names = [...locations]
    .sort(
      (a, b) =>
        matches(a) - matches(b) || order(a) - order(b) || a.localeCompare(b),
    )
    .map(dataLocationLabel)
  const shown = names.slice(0, HOSTED_IN_LISTED).join(", ")
  const more = names.length - HOSTED_IN_LISTED
  return `Hosted in ${shown}${more > 0 ? ` +${more} more` : ""}`
}

export function catalogRequest(
  filters: CatalogFilters,
  column: CatalogSortColumn,
  direction: "asc" | "desc",
  page: number,
  pageSize: number,
): CatalogQueryParams {
  return {
    skip: page * pageSize,
    limit: pageSize,
    search: filters.query.trim().slice(0, SEARCH_MAX_LENGTH) || undefined,
    provider: [...filters.providers].sort(),
    vendor: [...filters.vendors].sort(),
    type: [...filters.types].sort() as CatalogQueryParams["type"],
    input_modality: [...filters.inputModalities].sort(),
    output_modality: [...filters.outputModalities].sort(),
    capability: [
      ...filters.capabilities,
    ].sort() as CatalogQueryParams["capability"],
    min_context: filters.minContext || undefined,
    max_input: filters.maxInput || undefined,
    pricing: filters.pricing as CatalogQueryParams["pricing"],
    source: filters.source as CatalogQueryParams["source"],
    zero_data_retention: filters.zeroDataRetention || undefined,
    data_location: [...filters.dataLocations].sort(),
    released_within_days: filters.releasedWithinDays || undefined,
    sort: column,
    direction,
    include_facets: true,
  }
}

type PricedSummary = Pick<
  CatalogModelSummary,
  | "price_unit"
  | "min_input_price_per_million"
  | "min_output_price_per_million"
  | "offering_count"
  | "unpriced_count"
>

/**
 * A model's cheapest prices as its card names them, each in the unit it bills.
 * A token price keeps its two directions; a price in any other unit is one
 * number. A model whose offerings bill in different units has no cheapest
 * price, and says so rather than show a number in the wrong unit.
 */
export function listedPrices(model: PricedSummary): string[] {
  const input = model.min_input_price_per_million
  if (model.price_unit == null || input == null) {
    return [
      model.unpriced_count < model.offering_count
        ? "priced in several units"
        : "unpriced",
    ]
  }
  const output = model.min_output_price_per_million
  if (model.price_unit === "token") {
    return [
      `${formatRate(input)}/M input tokens`,
      ...(output == null ? [] : [`${formatRate(output)}/M output tokens`]),
    ]
  }
  return [formatPricedRate(input, pricingUnitOf(model.price_unit))]
}

/**
 * One cell of the table's price columns, in the unit the price bills: a dash
 * where the model has no such price, and the output side of a price in any
 * unit but tokens, which has none.
 */
export function listedRate(
  model: PricedSummary,
  side: "input" | "output",
): string {
  if (model.price_unit == null) {
    return side === "input" && model.unpriced_count < model.offering_count
      ? "several units"
      : "—"
  }
  if (side === "output" && model.price_unit !== "token") return "—"
  const value =
    side === "input"
      ? model.min_input_price_per_million
      : model.min_output_price_per_million
  return value == null
    ? "—"
    : `from ${formatPricedRate(value, pricingUnitOf(model.price_unit))}`
}

export function priceSourceLabel(
  source: CatalogOffering["price_source"],
): string {
  switch (source) {
    case "organization":
      return "your rate"
    case "deployment":
      return "custom"
    case "defaults":
      return "default"
    default:
      return "not priced"
  }
}

export function credentialLabel(
  credential: CatalogOffering["credential"],
): string {
  switch (credential) {
    case "organization":
      return "org key"
    case "hosted":
      return "hosted"
    default:
      return "deployment"
  }
}
