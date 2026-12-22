import type {
  ProviderFilterLists,
  ProviderFilterPreview,
  ProviderFilterSource,
} from "@/client"
import { formatNumber } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"

/** Chips a list shows in the tab before "+N more", and the dialog before "N selected". */
export const CHIP_LIMIT = 8
/** Characters a chip label keeps before it is cut, with the whole name in its `title`. */
export const LABEL_LIMIT = 32

/** Which filter a list belongs to: providers, or the companies that built the models. */
export type FilterKind = "providers" | "vendors"
export type FilterSide = "allowed" | "blocked"
/** Which side of the one-mode control the organization is restricting. */
export type RestrictionMode = "allow_all_except" | "only_allow"

const PLURAL = new Intl.PluralRules("en-US")

/** "1 model", "288 models": a grouped count and the noun it takes. */
export function countOf(
  count: number,
  singular: string,
  plural = `${singular}s`,
): string {
  return `${formatNumber(count)} ${PLURAL.select(count) === "one" ? singular : plural}`
}

/** A label cut near `max` characters, and whether it was. */
export function truncateLabel(
  label: string,
  max = LABEL_LIMIT,
): { text: string; isTruncated: boolean } {
  if (label.length <= max) return { text: label, isTruncated: false }
  return { text: `${label.slice(0, max - 1).trimEnd()}…`, isTruncated: true }
}

/** "A, B and C", or the first `shown` and "and N more" past them. */
export function namedList(names: readonly string[], shown: number): string {
  if (names.length <= shown) {
    if (names.length <= 1) return names.join("")
    return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`
  }
  return `${names.slice(0, shown).join(", ")} and ${formatNumber(names.length - shown)} more`
}

/** "A, B +5 more": a caption's shorter form, for a line that has to stay one line. */
export function clippedList(names: readonly string[], shown: number): string {
  const more = names.length - shown
  return `${names.slice(0, shown).join(", ")}${more > 0 ? ` +${formatNumber(more)} more` : ""}`
}

export function foldName(name: string): string {
  return name.trim().toLowerCase()
}

// Only hosted offerings use @ to pin a region. Key slugs and maker names are literal.
export function hostedName(name: string): string {
  return name.split("@")[0]
}

/** A scope's four lists, with the gateway's defaults where it sent none. */
export interface StoredFilters {
  allowed_providers: string[] | null
  blocked_providers: string[]
  allowed_vendors: string[] | null
  blocked_vendors: string[]
}

export function storedFilters(
  policy: ProviderFilterLists | undefined,
): StoredFilters {
  return {
    allowed_providers: policy?.allowed_providers?.length
      ? policy.allowed_providers
      : null,
    blocked_providers: policy?.blocked_providers ?? [],
    allowed_vendors: policy?.allowed_vendors?.length
      ? policy.allowed_vendors
      : null,
    blocked_vendors: policy?.blocked_vendors ?? [],
  }
}

/** The four lists as a request sends them; null or empty clears one. */
export interface ProviderFilterPayload {
  allowed_providers: string[] | null
  blocked_providers: string[] | null
  allowed_vendors: string[] | null
  blocked_vendors: string[] | null
}

/** Which side the one-mode control starts on. */
export function restrictionMode(filters: StoredFilters): RestrictionMode {
  return filters.allowed_providers !== null || filters.allowed_vendors !== null
    ? "only_allow"
    : "allow_all_except"
}

/** Whether `mode` holds any names. */
export function modeHasItems(
  mode: RestrictionMode,
  filters: StoredFilters,
): boolean {
  return mode === "only_allow"
    ? (filters.allowed_providers?.length ?? 0) > 0 ||
        (filters.allowed_vendors?.length ?? 0) > 0
    : filters.blocked_providers.length > 0 || filters.blocked_vendors.length > 0
}

/** What leaving `mode` clears and lifts, said before it happens. */
export function modeSwitchWarning(
  mode: RestrictionMode,
  filters: StoredFilters,
  scope: "organization" | "workspace",
): string {
  const isAllowing = mode === "only_allow"
  const side = isAllowing ? "allowed" : "blocked"
  const providers = listOf(filters, "providers", side).length
  const makers = listOf(filters, "vendors", side).length
  const cleared = [
    providers > 0 ? countOf(providers, `${side} provider`) : "",
    makers > 0 ? countOf(makers, `${side} model maker`) : "",
  ]
    .filter(Boolean)
    .join(" and ")
  const lifted = isAllowing
    ? "That limit stops applying"
    : providers + makers === 1
      ? "That block stops applying"
      : "Those blocks stop applying"
  const sentences = [
    `Switching clears the ${cleared} you saved.`,
    `${lifted} right away, and nothing is restricted here until you add to the new lists.`,
    scope === "workspace" ? "Your organization's rules still apply." : "",
  ]
  return sentences.filter(Boolean).join(" ")
}

export function mixedFilters(filters: StoredFilters): boolean {
  return (
    modeHasItems("only_allow", filters) &&
    modeHasItems("allow_all_except", filters)
  )
}

/** The stored lists with the side `mode` does not use cleared. */
export function modeFilters(
  mode: RestrictionMode,
  filters: StoredFilters,
): StoredFilters {
  return mode === "only_allow"
    ? { ...filters, blocked_providers: [], blocked_vendors: [] }
    : { ...filters, allowed_providers: null, allowed_vendors: null }
}

/**
 * The four lists to send for `mode`: the active side's names, and the opposite
 * side explicitly cleared so a name can never sit on both.
 */
export function filterPayload(
  mode: RestrictionMode,
  filters: StoredFilters,
  original?: StoredFilters,
): ProviderFilterPayload {
  if (original && mixedFilters(original)) return filters
  if (mode === "only_allow") {
    return {
      allowed_providers: filters.allowed_providers,
      allowed_vendors: filters.allowed_vendors,
      blocked_providers: null,
      blocked_vendors: null,
    }
  }
  return {
    allowed_providers: null,
    allowed_vendors: null,
    blocked_providers: filters.blocked_providers,
    blocked_vendors: filters.blocked_vendors,
  }
}

/** The wire field one list is stored under. */
export function listField(
  kind: FilterKind,
  side: FilterSide,
): keyof StoredFilters {
  return `${side}_${kind}` as const
}

/** The names one list holds; an unset allowed list holds none. */
export function listOf(
  filters: StoredFilters,
  kind: FilterKind,
  side: FilterSide,
): string[] {
  return filters[listField(kind, side)] ?? []
}

/** `filters` with one list replaced by `names`; an empty allowed list is unset. */
export function withList(
  filters: StoredFilters,
  kind: FilterKind,
  side: FilterSide,
  names: readonly string[],
): StoredFilters {
  const field = listField(kind, side)
  if (side === "allowed") {
    return { ...filters, [field]: names.length > 0 ? [...names] : null }
  }
  return { ...filters, [field]: [...names] }
}

/** Whether any list narrows what the organization may call. */
export function hasFilters(filters: StoredFilters): boolean {
  return (
    filters.allowed_providers !== null ||
    filters.blocked_providers.length > 0 ||
    filters.allowed_vendors !== null ||
    filters.blocked_vendors.length > 0
  )
}

/**
 * Which provider list keeps a source from the organization, if any: `blocked`
 * where one of its names is blocked, `allowed` where the allow list names none
 * of them. A key answers to its slug and its provider type, as in the gateway.
 */
export function providerExclusion(
  filters: StoredFilters,
  ...names: string[]
): FilterSide | null {
  const folded = names.map(foldName)
  const holds = (list: readonly string[]) =>
    list.some((entry) => folded.includes(foldName(entry)))
  if (holds(filters.blocked_providers)) return "blocked"
  if (filters.allowed_providers !== null && !holds(filters.allowed_providers)) {
    return "allowed"
  }
  return null
}

/**
 * A name folded for search: lowercased, with spaces and punctuation dropped,
 * so "Deep Infra", "DeepInfra" and "deepinfra" all find the same provider.
 */
export function searchKey(text: string): string {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "")
}

/** Whether any of `texts` contains the query, by {@link searchKey}. */
export function matchesSearch(query: string, ...texts: string[]): boolean {
  const needle = searchKey(query)
  return needle === "" || texts.some((text) => searchKey(text).includes(needle))
}

/** One choice the dialog offers: a provider or a maker, named and counted. */
export interface FilterOption {
  name: string
  label: string
  modelCount: number | null
  providerType?: string | null
  sources: readonly ProviderFilterSource[]
}

/**
 * Every name a list can hold, from the preview, plus any name stored on either
 * list that the preview no longer offers, so it can still be seen and removed.
 * Matched by folded name, since a stored name comes back lowercased while the
 * catalog keeps a maker's own casing.
 */
export function filterOptions(
  preview: ProviderFilterPreview | undefined,
  kind: FilterKind,
  stored: readonly string[],
): FilterOption[] {
  const offered: FilterOption[] =
    kind === "providers"
      ? (preview?.providers ?? []).map((option) => ({
          name: option.name,
          // A key reads as its own name; any other provider as it does on
          // every other page, so one provider has one name.
          label:
            option.sources.includes("own_key") && option.display_name
              ? option.display_name
              : providerDisplayName(option.name),
          modelCount: option.model_count,
          sources: option.sources,
          providerType: option.provider_type,
        }))
      : (preview?.vendors ?? []).map((option) => ({
          name: option.name,
          label: option.name,
          modelCount: option.model_count,
          sources: [],
        }))
  const known = new Set(offered.map((option) => foldName(option.name)))
  const missing = stored
    .filter((name) => !known.has(foldName(name)))
    .map((name) => ({
      name,
      label: storedLabel(kind, name),
      modelCount: null,
      sources: [],
    }))
  return [...offered, ...missing]
}

/** How a stored name reads: its option's label, or the name itself. */
export function labelOf(
  options: readonly FilterOption[],
  kind: FilterKind,
  name: string,
): string {
  const folded = foldName(name)
  const option = options.find((entry) => foldName(entry.name) === folded)
  return option ? option.label : storedLabel(kind, name)
}

/**
 * A stored name where the preview cannot say how it reads. The gateway stores
 * names lowercased, so an unknown maker is capitalized.
 */
export function storedLabel(kind: FilterKind, name: string): string {
  const known = providerDisplayName(name)
  if (kind === "providers" || known !== name) return known
  return name
    .replace(/(^|\s)\p{Ll}/gu, (start) => start.toUpperCase())
    .replace(/\bAi\b/g, "AI")
}

/**
 * What a draft does to the organization, in one or two sentences. The second
 * only where something is refused, so it never says "the other 0".
 */
export function impactLine(
  kept: number,
  total: number,
  organizationName: string,
): string {
  if (total === 0) return `${organizationName} reaches no models yet.`
  const keeps = `${organizationName} keeps ${formatNumber(kept)} of ${countOf(total, "model")}.`
  if (kept >= total) return keeps
  if (kept === 0) return `${keeps} Every request will be refused.`
  return `${keeps} Requests for the other ${formatNumber(total - kept)} will be refused.`
}

/**
 * The keys an allow-list draft turns off: every own-key option it does not
 * name. Empty for an unset list, which allows every provider.
 */
export function keysTurnedOff(
  options: readonly FilterOption[],
  draft: readonly string[],
): string[] {
  if (draft.length === 0) return []
  const named = new Set(draft.map(foldName))
  return options
    .filter(
      (option) =>
        option.sources.includes("own_key") &&
        !named.has(foldName(option.name)) &&
        !(option.providerType && named.has(foldName(option.providerType))),
    )
    .map((option) => option.label)
}

/** Whether a draft would leave the organization nothing it may call. */
export function refusesEverything(
  preview: Pick<ProviderFilterPreview, "kept_models" | "total_models">,
): boolean {
  return preview.kept_models === 0 && preview.total_models > 0
}

/** How many names a banner spells out before "and N more". */
export const BANNER_NAMES = 3

/**
 * What the Models page says about the organization's filters: one sentence per
 * list it sets, then how many models they hide. `vendorLabel` and
 * `providerLabel` name a stored maker or provider, which come back lowercased,
 * the way the filter dialog does.
 */
export function filtersSummary(
  filters: StoredFilters,
  hidden: number,
  vendorLabel: (name: string) => string = (name) => name,
  providerLabel: (name: string) => string = providerDisplayName,
): string {
  const providers = (names: readonly string[]) =>
    namedList(names.map(providerLabel), BANNER_NAMES)
  const vendors = (names: readonly string[]) =>
    namedList(names.map(vendorLabel), BANNER_NAMES)
  const sentences = [
    filters.allowed_providers
      ? `Prices come from your organization's allowed providers only: ${providers(filters.allowed_providers)}.`
      : "",
    filters.blocked_providers.length > 0
      ? `Your organization blocks ${providers(filters.blocked_providers)}.`
      : "",
    filters.allowed_vendors
      ? `Your organization only calls models by ${vendors(filters.allowed_vendors)}.`
      : "",
    filters.blocked_vendors.length > 0
      ? `Your organization blocks models by ${vendors(filters.blocked_vendors)}.`
      : "",
    hidden > 0
      ? `${countOf(hidden, "model")} ${hidden === 1 ? "is" : "are"} hidden.`
      : "",
  ]
  return sentences.filter(Boolean).join(" ")
}
