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

/** Each level's lists, which name the rule that set an offering aside. */
export interface LevelFilters {
  organization: StoredFilters
  workspace: StoredFilters
}

/** Which of a level's four lists keeps an offering out. */
export type FilterRule =
  | "blocked"
  | "not-allowed"
  | "maker-blocked"
  | "maker-not-allowed"
  | "unknown"

/**
 * The rule that keeps `offering` of a model by `vendor` out, read from the lists
 * of the level the gateway says filtered it.
 * A provider rule wins where both apply, since it is the one a pin runs into.
 */
export function filterRule(
  lists: LevelFilters,
  offering: Pick<
    CatalogOffering,
    "provider" | "provider_type" | "credential" | "filtered_by"
  >,
  vendor: string | null,
): FilterRule {
  const filters = lists[offering.filtered_by ?? "organization"]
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

const WORKSPACE_TAGS: Record<FilterRule, string> = {
  blocked: "Blocked in this workspace",
  "not-allowed": "Not allowed in this workspace",
  "maker-blocked": "Model maker blocked in this workspace",
  "maker-not-allowed": "Model maker not allowed in this workspace",
  unknown: "Filtered out in this workspace",
}

const ORGANIZATION_TAGS: Record<FilterRule, string> = {
  blocked: "Blocked by your organization",
  "not-allowed": "Not allowed by your organization",
  "maker-blocked": "Model maker blocked by your organization",
  "maker-not-allowed": "Model maker not allowed by your organization",
  unknown: "Filtered out by your organization",
}

/** A filtered offering's tag in the offerings table. */
export function filterTag(
  rule: FilterRule,
  offering: Pick<CatalogOffering, "filtered_by">,
): string {
  return offering.filtered_by === "workspace"
    ? WORKSPACE_TAGS[rule]
    : ORGANIZATION_TAGS[rule]
}

/** Why a request pinned to a filtered offering is refused, as a sentence. */
export function filterSentence(
  rule: FilterRule,
  offering: Pick<CatalogOffering, "provider" | "filtered_by">,
  vendor: string | null,
): string {
  const isWorkspace = offering.filtered_by === "workspace"
  const who = isWorkspace ? "This workspace" : "Your organization"
  const provider = providerDisplayName(offering.provider)
  switch (rule) {
    case "blocked":
      return `${who} blocks ${provider}`
    case "not-allowed":
      return `${who} allows only other providers`
    case "maker-blocked":
      return `${who} blocks models by ${vendor ?? "this maker"}`
    case "maker-not-allowed":
      return `${who} allows only other makers' models`
    case "unknown":
      return `${who}'s provider filters exclude ${provider}`
  }
}
