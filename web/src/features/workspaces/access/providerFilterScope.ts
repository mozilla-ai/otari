import type { ProviderFilterLists } from "@/client"
import {
  type FilterKind,
  foldName,
  providerExclusion,
  type StoredFilters,
  storedFilters,
} from "@/features/workspaces/access/providerFilters"
import {
  useOrganizationProviderFilters,
  useSetOrganizationProviderFilters,
} from "@/shared/api/organizations"
import {
  useSetWorkspaceProviderFilters,
  useWorkspaceProviderFilters,
} from "@/shared/api/workspaces"

/** Whose filter lists a control reads and writes, and the name it calls them by. */
export type FilterScope =
  | { kind: "organization"; name: string }
  | { kind: "workspace"; workspaceId: string; name: string }

export function useScopedProviderFilters(scope: FilterScope) {
  const organization = useOrganizationProviderFilters(
    scope.kind === "organization",
  )
  const workspace = useWorkspaceProviderFilters(
    scope.kind === "workspace" ? scope.workspaceId : null,
  )
  return scope.kind === "organization" ? organization : workspace
}

export function useSetScopedProviderFilters(scope: FilterScope) {
  const organization = useSetOrganizationProviderFilters()
  const workspace = useSetWorkspaceProviderFilters(
    scope.kind === "workspace" ? scope.workspaceId : "",
  )
  return scope.kind === "organization" ? organization : workspace
}

/** What a preview request adds to say which lists it is drafting. */
export function previewScope(scope: FilterScope): { workspace_id?: string } {
  return scope.kind === "workspace" ? { workspace_id: scope.workspaceId } : {}
}

/** The organization's lists around a workspace's, where the read carries them. */
export function inheritedFilters(
  data: { organization?: ProviderFilterLists } | object | undefined,
): StoredFilters | undefined {
  return data && "organization" in data && data.organization
    ? storedFilters(data.organization as ProviderFilterLists)
    : undefined
}

/** Whether the organization's lists keep a provider or model maker from a workspace. */
export function isInheritedBlock(
  inherited: StoredFilters | undefined,
  kind: FilterKind,
  ...names: string[]
): boolean {
  if (inherited === undefined) return false
  if (kind === "providers") {
    return providerExclusion(inherited, ...names) !== null
  }
  const folded = names.map(foldName)
  const holds = (list: readonly string[]) =>
    list.some((entry) => folded.includes(foldName(entry)))
  return (
    holds(inherited.blocked_vendors) ||
    (inherited.allowed_vendors !== null && !holds(inherited.allowed_vendors))
  )
}
