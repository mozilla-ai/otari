import {
  catalogRequest,
  EMPTY_CATALOG_LIST,
  SORT_OPTIONS,
} from "@/features/models/catalog"
import { readStoredView } from "@/features/models/ModelCatalogPage"
import { canManage } from "@/features/organization/roles"
import {
  filterPayload,
  hasFilters,
  restrictionMode,
  storedFilters,
} from "@/features/workspaces/access/providerFilters"
import { useCatalog, useProviderFilterPreview } from "@/shared/api/models"
import {
  useOrganizationContext,
  useOrganizationProviderFilters,
} from "@/shared/api/organizations"
import { useWorkspaceProviderFilters } from "@/shared/api/workspaces"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

const { filters, sort, tableSort, page, pageSize } = EMPTY_CATALOG_LIST

/** What Models opens on: its first page, unfiltered, in the stored view's order. */
export default function ModelCatalogReads() {
  const { selected, isSettled } = useSelectedWorkspace()
  const organization = useOrganizationContext()
  const ordering =
    readStoredView() === "table"
      ? tableSort
      : (SORT_OPTIONS.find((option) => option.value === sort) ??
        SORT_OPTIONS[0])
  useCatalog(
    {
      ...catalogRequest(
        filters,
        ordering.column,
        ordering.direction,
        page,
        pageSize,
      ),
      workspace_id: selected?.workspace_id,
    },
    isSettled,
  )
  const providerFilters = storedFilters(
    useOrganizationProviderFilters(canManage(organization.data)).data,
  )
  useProviderFilterPreview(
    filterPayload(restrictionMode(providerFilters), providerFilters),
    selected !== null && hasFilters(providerFilters),
  )
  useWorkspaceProviderFilters(selected?.workspace_id ?? null)
  return null
}
