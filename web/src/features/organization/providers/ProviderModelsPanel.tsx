import { useEffect, useState } from "react"
import {
  FiPlus,
  FiRefreshCw,
  FiRotateCcw,
  FiSlash,
  FiTag,
} from "react-icons/fi"

import type { OrgProviderKey, OrgProviderModel } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ConfirmRowAction } from "@/design-system/actions/ConfirmRowAction"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { TablePagination } from "@/design-system/data/TablePagination"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Toggle } from "@/design-system/forms/Toggle"
import { Badge } from "@/design-system/indicators/Badge"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { OfferedKindTabs } from "@/features/models/OfferedKindTabs"
import {
  filteredEmptyContent,
  OfferedModelFilters,
  type ServingFilter,
  servedParam,
  useModelSearchTerm,
} from "@/features/models/OfferedModelFilters"
import type { KindFilter } from "@/features/models/offeredKinds"
import { offeredPriceColumns } from "@/features/models/offeredPriceColumns"
import {
  useOrgProviderModels,
  useRefreshOrgProviderModelPricing,
  useRefreshOrgProviderModels,
  useSetOrgProviderModelEnabled,
  useWithdrawOrgProviderModel,
} from "@/shared/api/organizations"
import { useDeleteOrganizationPricing } from "@/shared/api/pricing"

import { OfferModelDialog } from "./OfferModelDialog"
import { refreshOutcome } from "./refreshOutcome"

// One provider key's models.
//
// Each row shows what the model costs this organization, which rung of the
// pricing ladder said so, and whether the runtime serves it. The switch is the
// row's off button: a model is withheld rather than withdrawn, so its row, its
// rate and its history stay where an admin can turn it back on. Withdrawing is
// the separate, rarer action, and it keeps the rate for the same reason.
//
// Two refreshes, because they ask different questions at different costs.
// Refresh models dials the provider, which can take the whole discovery timeout;
// Refresh pricing only re-reads the community dataset. An admin who wants the
// second should not wait on the first.
//
// No gate of its own: it renders inside a table a caller who cannot manage the
// organization never sees. `canEdit` is still a prop so the controls can be
// disabled rather than absent where that reads better, and so this is testable
// on its own.

// Typed rather than `string`, so the day a rung is renamed or added this stops
// compiling instead of quietly falling through to Unpriced. The spellings are
// the gateway's one `PriceSource` vocabulary, which the Models page names too.
function PriceSourceBadge({
  source,
}: {
  source: OrgProviderModel["price_source"]
}) {
  if (source === "organization") return <Badge tone="muted">Your rate</Badge>
  if (source === "deployment") return <Badge tone="muted">Deployment</Badge>
  if (source === "defaults") return <Badge tone="muted">Default</Badge>
  return <Badge tone="warn">Unpriced</Badge>
}

export function ProviderModelsPanel({
  providerKey,
  canEdit,
  onEditRate,
  page,
  pageSize,
  onPageChange,
  onPageSizeChange,
  kind,
  onKindChange,
  serving,
  onServingChange,
  search,
  onSearchChange,
}: {
  providerKey: OrgProviderKey
  canEdit: boolean
  /** Opens the organization's rate editor on one model, on the page above. */
  onEditRate: (model: OrgProviderModel) => void
  /**
   * Which page of models is shown. Owned by the page above, which keeps it in
   * the URL: an expanded panel is worth sharing, and so is where you were in it.
   */
  page: number
  pageSize: number
  onPageChange: (page: number) => void
  onPageSizeChange: (size: number) => void
  /** Which kind of model is shown, empty for every kind. Owned above, in the URL, as the page is. */
  kind: KindFilter
  onKindChange: (kind: KindFilter) => void
  /** Served models, withheld ones, or both. Owned above, in the URL, as the kind is. */
  serving: ServingFilter
  onServingChange: (serving: ServingFilter) => void
  /** What is typed into the model search. Owned above, in the URL, as the kind is. */
  search: string
  onSearchChange: (search: string) => void
}) {
  const term = useModelSearchTerm(search)
  const models = useOrgProviderModels(
    providerKey.id,
    page,
    pageSize,
    kind,
    term,
    servedParam(serving),
  )
  const setEnabled = useSetOrgProviderModelEnabled(providerKey.id)
  const withdraw = useWithdrawOrgProviderModel(providerKey.id)
  const clearRate = useDeleteOrganizationPricing()
  const refreshModels = useRefreshOrgProviderModels(providerKey.id)
  const refreshPricing = useRefreshOrgProviderModelPricing(providerKey.id)

  const [isOffering, setIsOffering] = useState(false)
  const [offerOpenCount, setOfferOpenCount] = useState(0)
  const [pendingWithdraw, setPendingWithdraw] = useState<OrgProviderModel>()

  // Fresh on every open and untouched through the exit, the rule the page above
  // follows for its own form.
  const openOffer = () => {
    setOfferOpenCount((n) => n + 1)
    setIsOffering(true)
  }

  const rows = models.data?.data ?? []
  // The last refresh's outcome, worth a sentence either way: silence after a
  // press reads as a button that did nothing. Cleared by the next change made
  // here, so it never describes a list that has moved on.
  const outcome = [
    refreshModels.data && refreshOutcome(refreshModels.data, "models"),
    refreshPricing.data && refreshOutcome(refreshPricing.data, "pricing"),
  ]
    .filter(Boolean)
    .join(" ")
  const clearOutcome = () => {
    // Resetting one in flight would drop its spinner and its answer.
    if (!refreshModels.isPending) refreshModels.reset()
    if (!refreshPricing.isPending) refreshPricing.reset()
  }

  const columns: DataTableColumn<OrgProviderModel>[] = [
    {
      id: "model",
      header: "Model",
      isRowHeader: true,
      cell: (row) => row.model,
    },
    ...offeredPriceColumns<OrgProviderModel>(),
    {
      id: "source",
      header: "Rate",
      cell: (row) => <PriceSourceBadge source={row.price_source} />,
    },
    {
      id: "enabled",
      header: "Serving",
      cell: (row) => (
        <Toggle
          isSelected={row.enabled}
          // Three reasons a switch is not yours to move. Only the row being
          // written, not every row: one in-flight toggle must not freeze the
          // rest of the table. And an unpriced model cannot be switched *on*,
          // which the server refuses too, so the control says so rather than
          // taking a press and answering with a banner. Switching one off stays
          // available, so a row that reached that state some other way can
          // still be withdrawn.
          isDisabled={
            !canEdit ||
            (setEnabled.isPending &&
              setEnabled.variables?.modelId === row.id) ||
            (!row.enabled && !row.price_source)
          }
          label={
            !row.enabled && !row.price_source
              ? `${row.model} has no rate yet, so it cannot be served`
              : `Serve ${row.model}`
          }
          onChange={(enabled) => {
            clearOutcome()
            setEnabled.mutate({ modelId: row.id, enabled })
          }}
        />
      ),
    },
    {
      id: "actions",
      header: "Actions",
      align: "end",
      cell: (row) =>
        canEdit ? (
          <RowActionRow>
            <RowAction
              onPress={() => onEditRate(row)}
              icon={FiTag}
              label="Set your rate…"
              ariaLabel={`Set your rate for ${row.model}`}
            />
            {/* Only where there is one to clear. Removing the organization's own
                rate returns the model to whatever priced it before: the
                deployment's list, or the community default a later refresh
                re-seeds. */}
            {row.price_source === "organization" && row.pricing_id ? (
              <ConfirmRowAction
                icon={FiRotateCcw}
                label={`Use the default rate for ${row.model}`}
                confirmLabel="Use default"
                isPending={clearRate.isPending}
                onConfirm={() =>
                  clearRate.mutate(row.pricing_id as string, {
                    onSuccess: clearOutcome,
                  })
                }
              />
            ) : null}
            {/* Quiet at rest. The confirm dialog is where this action states
                its consequence, and a row wearing the danger ink before anyone
                has armed it spends the color on a row that is fine. */}
            <RowAction
              onPress={() => setPendingWithdraw(row)}
              icon={FiSlash}
              label="Stop offering…"
              ariaLabel={`Stop offering ${row.model}`}
            />
          </RowActionRow>
        ) : null,
    },
  ]

  // Withdrawing a later page's last model leaves nothing on it to page back from.
  const isPastEnd =
    page > 0 &&
    !models.isFetching &&
    !models.isPlaceholderData &&
    models.data?.data.length === 0
  const lastPage = Math.max(
    0,
    Math.ceil((models.data?.count ?? 0) / pageSize) - 1,
  )
  useEffect(() => {
    if (isPastEnd) onPageChange(Math.min(page - 1, lastPage))
  }, [isPastEnd, page, lastPage, onPageChange])

  if (models.isPending && !models.data) {
    return <PageLoading label="Loading models…" />
  }

  // A failed list is not an empty one: with a settled error, rendering "no
  // models yet" would tell an admin their catalog is gone. A filter with no
  // models left is an empty table, not this, and so is a search's answer still
  // shown while the list it was cleared to loads.
  const isEmptyCatalog =
    !models.error &&
    !models.isPlaceholderData &&
    page === 0 &&
    rows.length === 0 &&
    kind === "" &&
    serving === "" &&
    term === ""

  return (
    <>
      <div className="flex flex-col gap-3">
        <div className="flex min-w-0 flex-col">
          <h3 className="text-title">Models on {providerKey.name}</h3>
          <p className="text-caption">
            Priced for this organization only, per million tokens for text
            models. An image, audio or video model's price is in its own unit,
            named when you hover it, and beside it on a phone. A model nothing
            prices is offered but not served, and stays off until it has a rate.
          </p>
        </div>
        {canEdit || !isEmptyCatalog ? (
          <div className="flex flex-wrap items-center gap-2">
            {canEdit ? (
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="ghost"
                  className="min-h-11 md:min-h-9"
                  isPending={refreshModels.isPending}
                  onPress={() => {
                    clearOutcome()
                    refreshModels.mutate()
                  }}
                >
                  <FiRefreshCw aria-hidden className="size-4" />
                  Refresh models
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  className="min-h-11 md:min-h-9"
                  isPending={refreshPricing.isPending}
                  onPress={() => {
                    clearOutcome()
                    refreshPricing.mutate()
                  }}
                >
                  <FiRefreshCw aria-hidden className="size-4" />
                  Refresh pricing
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  className="min-h-11 md:min-h-9"
                  onPress={openOffer}
                >
                  <FiPlus aria-hidden className="size-4" />
                  Add model
                </Button>
              </div>
            ) : null}
            {isEmptyCatalog ? null : (
              <OfferedModelFilters
                providerName={providerKey.name}
                serving={serving}
                onServingChange={onServingChange}
                search={search}
                onSearchChange={onSearchChange}
              />
            )}
          </div>
        ) : null}
      </div>

      <ErrorBanner
        error={
          models.error ??
          setEnabled.error ??
          clearRate.error ??
          refreshModels.error ??
          refreshPricing.error
        }
      />
      {outcome ? (
        <p className="text-caption" role="status">
          {outcome}
        </p>
      ) : null}

      {isEmptyCatalog ? (
        <EmptyState
          title="No models offered yet"
          description="Refresh to offer what this provider lists, or add a model by name for a backend that publishes no list."
          actionLabel={canEdit ? "Refresh models" : undefined}
          onAction={canEdit ? () => refreshModels.mutate() : undefined}
          isActionDisabled={refreshModels.isPending}
        />
      ) : (
        <>
          {models.data ? (
            <OfferedKindTabs
              counts={models.data.type_counts}
              shown={kind}
              onShow={onKindChange}
            />
          ) : null}
          <TableScrollFrame className="otari-offered-models-table">
            <DataTable
              ariaLabel={`Models on ${providerKey.name}`}
              mobileLayout="cards"
              columns={columns}
              rows={rows}
              getRowKey={(row) => row.id}
              isLoading={models.isLoading}
              emptyContent={filteredEmptyContent(term, serving)}
            />
          </TableScrollFrame>
          <TablePagination
            page={page}
            pageSize={pageSize}
            total={models.data?.count ?? null}
            rowsOnPage={rows.length}
            onPageChange={onPageChange}
            onPageSizeChange={onPageSizeChange}
            isFetching={models.isFetching}
            // Lower case and plural, which is this prop's contract: it is
            // suffixed onto the control names, not used as a heading.
            label={`models on ${providerKey.name}`}
          />
        </>
      )}

      <OfferModelDialog
        key={offerOpenCount}
        providerKey={providerKey}
        isOpen={isOffering}
        onOpenChange={setIsOffering}
        onOffered={() => {
          clearOutcome()
          setIsOffering(false)
        }}
      />

      <ConfirmDialog
        isOpen={pendingWithdraw !== undefined}
        onOpenChange={(open) => {
          if (open) return
          setPendingWithdraw(undefined)
          withdraw.reset()
        }}
        heading="Stop offering this model?"
        body={
          pendingWithdraw
            ? `${pendingWithdraw.model} leaves this organization's catalog. Its rate and its history stay, so offering it again finds the rate where you left it. To withhold it temporarily, use the Serving switch instead.`
            : null
        }
        confirmLabel="Stop offering"
        isPending={withdraw.isPending}
        error={withdraw.error}
        onConfirm={() => {
          if (!pendingWithdraw) return
          withdraw.mutate(pendingWithdraw.id, {
            onSuccess: () => {
              clearOutcome()
              setPendingWithdraw(undefined)
            },
          })
        }}
      />
    </>
  )
}
