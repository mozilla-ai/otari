import { useEffect, useState } from "react"

import type { SearchToolsResponse } from "@/client"
import { Button } from "@/design-system/actions/Button"
import {
  PAGE_SIZE_OPTIONS,
  rowsOnPageOf,
} from "@/design-system/data/TablePagination"
import { Dialog, DialogSection } from "@/design-system/feedback/Dialog"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { ToolRateForm } from "@/features/toolPricing/ToolRateForm"
import { type ToolRateRow, toRowId } from "@/features/toolPricing/toolRates"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { usePricesInEffect } from "@/shared/api/pricing"
import { useSettings } from "@/shared/api/settings"
import {
  useSearchProviders,
  useSearchTools,
  useSearchToolsPage,
  useToolSettings,
  useUpdateToolSettings,
} from "@/shared/api/tools"

import { RemoveWebToolDialog } from "./RemoveWebToolDialog"
import { WebSearchSettings } from "./WebSearchSettings"
import { WebToolDialog } from "./WebToolDialog"
import { WebToolsTable, type WebToolTableRow } from "./WebToolsTable"
import {
  BUILTIN_FETCH,
  isNoSearch,
  type ListedWebTool,
  listWebTools,
  ORGANIZATION_KEY_RATE,
  ORGANIZATION_KEY_ROW,
  rateOnly,
  type ToolPrice,
  type WebToolKind,
} from "./webTools"

// The search and fetch tools this deployment runs for every workspace, what
// each call costs, and which tool each of the model's web tools uses.
//
// Deployment-scoped and operator-only: `/search-tools` and the writes to
// `/pricing` and `/tool-settings` refuse anyone else with a 403, so the rail
// shows the row and the page words the refusal itself, asking nothing first.
// The workspace's own web access stays on Tools > Web search.

type ToolDialogState =
  | { type: "none" }
  | { type: "add"; kind: WebToolKind }
  | { type: "edit"; tool: ListedWebTool }
  | { type: "price"; row: ToolRateRow; current: number | undefined }
  | { type: "remove"; tool: ListedWebTool }

function useWebToolPage(kind: WebToolKind, enabled: boolean) {
  const [paging, setPaging] = useState({
    page: 0,
    pageSize: PAGE_SIZE_OPTIONS[0],
  })
  const query = useSearchToolsPage(kind, paging, enabled)
  const { page, pageSize } = paging
  const completePage =
    page === 0 && !query.isPlaceholderData && !query.data?.has_more
      ? query.data
      : undefined
  const total = query.data?.stored_total ?? completePage?.stored.length ?? null
  const lastPage =
    total === null ? page : Math.max(0, Math.ceil(total / pageSize) - 1)

  useEffect(() => {
    if (!query.isPlaceholderData && page > lastPage) {
      setPaging({ page: lastPage, pageSize })
    }
  }, [lastPage, page, pageSize, query.isPlaceholderData])

  return {
    query,
    completePage,
    pagination: {
      ...paging,
      total,
      rowsOnPage:
        (query.isPlaceholderData
          ? rowsOnPageOf(total, page, pageSize)
          : query.data?.stored.length) ?? 0,
      onPageChange: (page: number) => setPaging({ page, pageSize }),
      onPageSizeChange: (pageSize: number) => setPaging({ page: 0, pageSize }),
      isFetching: query.isFetching,
      hasNextFallback: query.data?.has_more,
      label: `stored ${kind} tools`,
    },
  }
}

export function WebSearchPage() {
  const { isOperator, isSettled } = useDeploymentOperator()
  const {
    query: searchList,
    pagination: searchPaging,
    completePage: completeSearchPage,
  } = useWebToolPage("search", isOperator)
  const {
    query: fetchList,
    pagination: fetchPaging,
    completePage: completeFetchPage,
  } = useWebToolPage("fetch", isOperator)
  const searchCatalog = useSearchProviders("search", isOperator)
  const fetchCatalog = useSearchProviders("fetch", isOperator)
  const toolSettings = useToolSettings(isOperator)
  const settings = useSettings(isOperator)
  const setDefault = useUpdateToolSettings()
  const [dialog, setDialog] = useState<ToolDialogState>({ type: "none" })
  const [openCount, setOpenCount] = useState(0)
  const [dialogInventory, setDialogInventory] = useState<{
    search?: SearchToolsResponse
    fetch: SearchToolsResponse
  }>()
  const dialogKind =
    dialog.type === "add"
      ? dialog.kind
      : dialog.type === "edit"
        ? dialog.tool.kind
        : undefined
  const needsSearchInventory = dialog.type === "add"
  const needsFetchInventory = needsSearchInventory || dialogKind === "search"
  const searchInventoryQuery = useSearchTools(
    "search",
    isOperator && needsSearchInventory && !completeSearchPage,
  )
  const fetchInventoryQuery = useSearchTools(
    "fetch",
    isOperator && needsFetchInventory && !completeFetchPage,
  )
  const currentSearchInventory = needsSearchInventory
    ? (completeSearchPage ?? searchInventoryQuery.data)
    : undefined
  const currentFetchInventory = needsFetchInventory
    ? (completeFetchPage ?? fetchInventoryQuery.data)
    : undefined
  // A create can make the first page incomplete before the full inventory arrives.
  if (
    currentFetchInventory &&
    (!needsSearchInventory || currentSearchInventory) &&
    (dialogInventory?.search !== currentSearchInventory ||
      dialogInventory?.fetch !== currentFetchInventory)
  ) {
    setDialogInventory({
      search: currentSearchInventory,
      fetch: currentFetchInventory,
    })
  }
  const searchInventory = currentSearchInventory ?? dialogInventory?.search
  const fetchInventory = currentFetchInventory ?? dialogInventory?.fetch
  const waitingForSearch = needsSearchInventory && !searchInventory
  const waitingForFetch = needsFetchInventory && !fetchInventory
  const inventoryError =
    (waitingForSearch && searchInventoryQuery.error) ||
    (waitingForFetch && fetchInventoryQuery.error)

  // Gated on the answer as well as the queries: a disabled query still answers
  // whatever another page left in the cache.
  const searchTools = isOperator ? listWebTools("search", searchList.data) : []
  const fetchTools = isOperator ? listWebTools("fetch", fetchList.data) : []
  // A tool's price comes with the listing; the organization keys' rows are
  // read as rows.
  const priceKeys = [
    { kind: "model" as const, modelKey: ORGANIZATION_KEY_RATE.search },
    { kind: "model" as const, modelKey: ORGANIZATION_KEY_RATE.fetch },
  ]
  const reads = usePricesInEffect(priceKeys, isOperator)

  if (!isSettled) return <PageLoading label="Loading web search…" />
  if (!isOperator) {
    return (
      <PageStack>
        <PageIntro title="Web search" />
        <EmptyState
          title="Web search is not available to you"
          description="Setting up the search and fetch tools this deployment runs is for its operators. Ask one of them if you need access here."
        />
      </PageStack>
    )
  }

  const readOf = new Map(
    priceKeys.map((key, index) => [toRowId(key), reads[index]]),
  )
  const modelRead = (modelKey: string) =>
    readOf.get(toRowId({ kind: "model", modelKey }))
  const organizationKeyPrice = (kind: WebToolKind): ToolPrice =>
    rateOnly(modelRead(ORGANIZATION_KEY_RATE[kind]))
  const rowsFor = (
    kind: WebToolKind,
    tools: readonly ListedWebTool[],
  ): WebToolTableRow[] => [
    ...tools.map((tool) => ({
      type: "tool" as const,
      tool,
      price: tool.price,
    })),
    { type: "organization" as const, price: organizationKeyPrice(kind) },
  ]
  const searchRows = rowsFor("search", searchTools)
  const fetchRows = rowsFor("fetch", fetchTools)

  const fields = toolSettings.data?.fields ?? []
  const settingOf = (key: string) => {
    const value = fields.find((field) => field.key === key)?.value
    return typeof value === "string" ? value : ""
  }
  const searchDefault = isNoSearch(settingOf("web_search_default_tool"))
    ? ""
    : settingOf("web_search_default_tool")
  const fetchDefault = settingOf("web_fetch_default_tool") || BUILTIN_FETCH
  const showPricingWarning =
    !completeSearchPage ||
    !completeFetchPage ||
    [...searchRows, ...fetchRows].some((row) => row.price.state === "unpriced")
  // The page below the title waits for the tools, since the organization-key
  // row alone would be pushed down by every tool listed above it, and for
  // whether the require_pricing banner over them shows: the setting, and when it is on,
  // the rates that decide whether any row is unpriced.
  const isLayoutKnown =
    !searchList.isPending &&
    !fetchList.isPending &&
    !settings.isPending &&
    (settings.data?.require_pricing !== true ||
      reads.every((read) => !read.isPending))
  const openAdd = (kind: WebToolKind) => {
    setDialogInventory(undefined)
    setOpenCount((count) => count + 1)
    setDialog({ type: "add", kind })
  }
  const close = () => {
    setDialogInventory(undefined)
    setDialog({ type: "none" })
  }
  const priceRow = (
    kind: ToolRateRow["kind"],
    modelKey: string,
    label: string,
  ): ToolRateRow => ({ kind, modelKey, label, role: "" })
  const currentOf = (price: ToolPrice) =>
    price.state === "own" ? price.perCall : undefined

  const tableProps = (kind: WebToolKind) => ({
    kind,
    providers:
      (kind === "search" ? searchCatalog.data : fetchCatalog.data) ?? [],
    fetchDefault,
    onAdd: () => openAdd(kind),
    onEdit: (tool: ListedWebTool) => setDialog({ type: "edit", tool }),
    onEditPrice: (tool: ListedWebTool) =>
      setDialog({
        type: "price",
        row: priceRow(kind, tool.name, tool.name),
        current: currentOf(tool.price),
      }),
    onEditOrganizationKeyPrice: () =>
      setDialog({
        type: "price",
        row: priceRow(
          "model",
          ORGANIZATION_KEY_RATE[kind],
          ORGANIZATION_KEY_ROW[kind].label,
        ),
        current: currentOf(organizationKeyPrice(kind)),
      }),
    onRemove: (tool: ListedWebTool) => setDialog({ type: "remove", tool }),
    onSetDefault: (name: string | null) =>
      setDefault.mutate(
        kind === "search"
          ? { web_search_default_tool: name }
          : { web_fetch_default_tool: name },
      ),
    isSettingDefault: setDefault.isPending,
  })

  return (
    <PageStack>
      <PageIntro title="Web search" />

      <ErrorBanner
        error={searchCatalog.error ?? fetchCatalog.error ?? setDefault.error}
      />
      {isLayoutKnown ? (
        <>
          {showPricingWarning && settings.data?.require_pricing === true ? (
            <InfoBanner tone="warning">
              require_pricing is on, so a call on an unpriced tool is refused
              with 402 before it runs. A rate of 0 prices a tool as free.
            </InfoBanner>
          ) : null}

          <WebToolsTable
            {...tableProps("search")}
            rows={searchRows}
            pagination={searchPaging}
            defaultName={searchDefault}
            isLoading={searchList.isLoading}
            error={searchList.error}
          />
          <WebToolsTable
            {...tableProps("fetch")}
            rows={fetchRows}
            pagination={fetchPaging}
            defaultName={fetchDefault}
            isLoading={fetchList.isLoading}
            error={fetchList.error}
          />

          <ErrorBanner error={toolSettings.error} />
          <WebSearchSettings fields={fields} disabled={!toolSettings.data} />
        </>
      ) : (
        <PageLoading label="Loading web search…" />
      )}

      {dialogKind && !waitingForSearch && !waitingForFetch ? (
        <WebToolDialog
          // Every opening starts from blank, or from the stored tool.
          key={dialog.type === "edit" ? dialog.tool.name : openCount}
          kind={dialogKind}
          editing={dialog.type === "edit" ? dialog.tool : undefined}
          providers={
            (dialogKind === "search"
              ? searchCatalog.data
              : fetchCatalog.data) ?? []
          }
          takenNames={
            searchInventory && fetchInventory
              ? [
                  ...searchInventory.stored,
                  ...searchInventory.config,
                  ...fetchInventory.stored,
                  ...fetchInventory.config,
                ].map((tool) => tool.name)
              : []
          }
          fetchTools={listWebTools("fetch", fetchInventory)}
          fetchProviders={fetchCatalog.data ?? []}
          fetchDefault={fetchDefault}
          currentPrice={
            dialog.type === "edit" ? currentOf(dialog.tool.price) : undefined
          }
          onClose={close}
          onAddAnother={() => openAdd(dialogKind)}
        />
      ) : dialogKind ? (
        <Dialog
          isOpen
          onOpenChange={(open) => {
            if (!open) close()
          }}
          title="Tool inventory"
          actions={
            inventoryError ? (
              <Button
                onPress={() => {
                  if (waitingForSearch && searchInventoryQuery.isError) {
                    void searchInventoryQuery.refetch()
                  }
                  if (waitingForFetch && fetchInventoryQuery.isError) {
                    void fetchInventoryQuery.refetch()
                  }
                }}
              >
                Retry
              </Button>
            ) : undefined
          }
        >
          <DialogSection>
            {inventoryError ? (
              <ErrorBanner error={inventoryError} />
            ) : (
              <PageLoading label="Loading the tool inventory…" />
            )}
          </DialogSection>
        </Dialog>
      ) : null}
      {dialog.type === "price" ? (
        <ToolRateForm
          key={`${dialog.row.kind}:${dialog.row.modelKey}`}
          row={dialog.row}
          current={dialog.current}
          onClose={close}
        />
      ) : null}
      {dialog.type === "remove" ? (
        <RemoveWebToolDialog
          key={dialog.tool.name}
          tool={dialog.tool}
          isDefault={
            dialog.tool.name ===
            (dialog.tool.kind === "search" ? searchDefault : fetchDefault)
          }
          onClose={close}
        />
      ) : null}
    </PageStack>
  )
}
