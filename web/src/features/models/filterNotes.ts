import type { CatalogOffering } from "@/client"
import {
  foldName,
  hostedName,
  providerExclusion,
  type StoredFilters,
} from "@/features/workspaces/access/providerFilters"
import { providerDisplayName } from "@/shared/helpers/providers"

/** The ink a filtered model or offering takes, its marks included. */
export const FILTERED_INK = "text-subtle [&_*]:text-subtle [&_img]:opacity-60"

/** Which of the organization's four lists keeps an offering out. */
export type FilterRule =
  | "blocked"
  | "not-allowed"
  | "maker-blocked"
  | "maker-not-allowed"
  | "unknown"

/**
 * The rule that keeps `offering` of a model by `vendor` from the organization.
 * A provider rule wins where both apply, since it is the one a pin runs into.
 */
export function filterRule(
  filters: StoredFilters,
  offering: Pick<CatalogOffering, "provider" | "provider_type" | "credential">,
  vendor: string | null,
): FilterRule {
  // Only an organization's key also answers to its provider type, as in the gateway.
  const side =
    offering.credential === "organization"
      ? providerExclusion(filters, offering.provider, offering.provider_type)
      : providerExclusion(
          filters,
          offering.credential === "hosted"
            ? hostedName(offering.provider)
            : offering.provider,
        )
  if (side === "blocked") return "blocked"
  if (side === "allowed") return "not-allowed"
  const maker = foldName(vendor ?? "Other")
  if (filters.blocked_vendors.some((entry) => foldName(entry) === maker)) {
    return "maker-blocked"
  }
  if (
    filters.allowed_vendors !== null &&
    !filters.allowed_vendors.some((entry) => foldName(entry) === maker)
  ) {
    return "maker-not-allowed"
  }
  return "unknown"
}

/** A filtered offering's tag in the offerings table. */
export function filterTag(rule: FilterRule): string {
  switch (rule) {
    case "blocked":
      return "Blocked by your organization"
    case "not-allowed":
      return "Not allowed by your organization"
    case "maker-blocked":
      return "Model maker blocked by your organization"
    case "maker-not-allowed":
      return "Model maker not allowed by your organization"
    case "unknown":
      return "Filtered out by your organization"
  }
}

/** Why a request pinned to a filtered offering is refused, as a sentence. */
export function filterSentence(
  rule: FilterRule,
  offering: Pick<CatalogOffering, "provider">,
  vendor: string | null,
): string {
  switch (rule) {
    case "blocked":
      return `Your organization blocks ${providerDisplayName(offering.provider)}`
    case "not-allowed":
      return "Your organization allows only other providers"
    case "maker-blocked":
      return `Your organization blocks models by ${vendor ?? "this maker"}`
    case "maker-not-allowed":
      return "Your organization allows only other makers' models"
    case "unknown":
      return `Your organization's provider filters exclude ${providerDisplayName(offering.provider)}`
  }
}
