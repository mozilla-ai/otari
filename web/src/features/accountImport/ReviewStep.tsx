import { Link } from "@tanstack/react-router"
import { type RefObject, useState } from "react"
import type { ImportItemKind, ImportPlan, ImportPlanItem } from "@/client"
import { DialogSection } from "@/design-system/feedback/Dialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { DisclosureRow } from "@/design-system/navigation/DisclosureRow"
import { formatNumber } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import { ImportErrorNotice } from "./ImportErrorNotice"
import { needsRescan } from "./importErrors"
import { INLINE_LINK } from "./importFace"
import { PlanItemRow, settingLabel } from "./PlanItemRow"
import { foundLine, listed, notReadLine, priceEditorSearch } from "./planFormat"
import {
  isCreated,
  isPasteable,
  outcomeLine,
  type ReviewChoices,
  routeOf,
  selectedSecrets,
  selectionCounts,
  toggleItem,
  turnsOnFallback,
  unacknowledgedRows,
  usableSecrets,
} from "./planSelection"
import { RoutingChoice } from "./RoutingChoice"

/** The Review groups, in the order the dialog lists them. */
type Group =
  | "moves_as_is"
  | "moves_with_change"
  | "provider_keys"
  | "stays_behind"
  | "already_in_otari"

const GROUPS: readonly { group: Group; label: string }[] = [
  { group: "moves_as_is", label: "Moves as is" },
  { group: "moves_with_change", label: "Moves with a change" },
  { group: "provider_keys", label: "Provider keys" },
  { group: "stays_behind", label: "Stays at OpenRouter" },
  { group: "already_in_otari", label: "Already in Otari" },
]

/**
 * The groups whose rows can be chosen, the first of which starts open unless
 * it holds more rows than draw at once without a noticeable pause.
 */
const SELECTABLE: ReadonlySet<Group> = new Set([
  "moves_as_is",
  "moves_with_change",
  "provider_keys",
])
const MAX_ROWS_OPEN_AT_START = 200

const KINDS: readonly { kind: ImportItemKind; label: string }[] = [
  { kind: "key", label: "API keys" },
  { kind: "budget", label: "Spend limits" },
  { kind: "provider_key", label: "Provider keys" },
  { kind: "workspace", label: "OpenRouter workspaces" },
  { kind: "setting", label: "Settings" },
]

/**
 * Which group a row shows in. The plan's status decides, except that a
 * provider key to paste is its own optional group, a row already imported is
 * "Already in Otari", a provider key that cannot be pasted stays at
 * OpenRouter, and a key carrying its changed limit moves with a change.
 */
function groupOf(
  item: ImportPlanItem,
  pairedBudget: ImportPlanItem | undefined,
): Group {
  if (isPasteable(item)) return "provider_keys"
  if (item.already_imported) return "already_in_otari"
  if (item.status === "stays_behind") return "stays_behind"
  if (item.status === "needs_you") return "stays_behind"
  if (
    item.kind === "key" &&
    pairedBudget &&
    !pairedBudget.already_imported &&
    pairedBudget.status !== "stays_behind"
  )
    return "moves_with_change"
  return item.status
}

/** "Presets, Guardrails, old-prototype": what stays, each name once, as named. */
function stayingNames(rows: readonly ImportPlanItem[]): string {
  return [
    ...new Set(
      rows.map((item) =>
        item.setting ? settingLabel(item.setting.topic) : item.title,
      ),
    ),
  ].join(", ")
}

/** A reachable model as the price editor names it: `openai:gpt-4o-mini`. */
function editorId({ provider, model }: { provider: string; model: string }) {
  const own = model.startsWith(`${provider}/`)
    ? model.slice(provider.length + 1)
    : model
  return `${provider}:${own}`
}

/** A key and its own limit, which Review shows as one row. */
function pairBudgets(plan: ImportPlan): Map<string, ImportPlanItem> {
  const byId = new Map(plan.items.map((item) => [item.id, item]))
  const budgetOfKey = new Map<string, ImportPlanItem>()
  for (const item of plan.items) {
    const keyId = item.budget?.key_item_id
    const key = keyId ? byId.get(keyId) : undefined
    // Unless only one of them came over in an earlier import.
    if (
      item.kind === "budget" &&
      key &&
      key.already_imported === item.already_imported
    )
      budgetOfKey.set(key.id, item)
  }
  return budgetOfKey
}

/**
 * Nothing left to create but optional provider keys: a re-run that finds
 * every key and limit already in Otari.
 */
export function hasNothingNew(plan: ImportPlan): boolean {
  return !plan.items.some(
    (item) =>
      item.selectable &&
      !item.already_imported &&
      (item.kind === "key" || item.kind === "budget"),
  )
}

/** Every key and limit came over in an earlier import, none left behind expired. */
function allImported(plan: ImportPlan): boolean {
  const rows = plan.items.filter(
    (item) => item.kind === "key" || item.kind === "budget",
  )
  return rows.length > 0 && rows.every((item) => item.already_imported)
}

/**
 * Review: the outcome in one sentence and what the scan found, then the one
 * decision (how Otari reaches models), then every row in counted groups. What
 * stays at OpenRouter is named without opening anything.
 */
export function ReviewBody({
  plan,
  choices,
  onChoicesChange,
  workspaceName,
  applyError,
  rescanError,
  refusalRef,
}: {
  plan: ImportPlan
  choices: ReviewChoices
  /** Applied to the choices as they are when it runs, which a late answer needs. */
  onChoicesChange: (update: (current: ReviewChoices) => ReviewChoices) => void
  /** The name of the plan's workspace, where the keys go; `""` if unknown. */
  workspaceName: string
  /** A refused apply, said at the top with how to go on. */
  applyError: unknown
  rescanError: unknown
  /** Where a refused apply is said, which takes focus when it is. */
  refusalRef: RefObject<HTMLDivElement | null>
}) {
  const { selection, secrets, acknowledged, fallback } = choices
  const budgetOfKey = pairBudgets(plan)
  const pairedBudgetIds = new Set(
    [...budgetOfKey.values()].map((item) => item.id),
  )
  // How many keys each OpenRouter workspace could send over this time (one
  // that can send none has nothing to say here), and how many it sends, which
  // the plan's own count (every key it holds) is not.
  const movableKeys = new Map<string, number>()
  const movingKeys = new Map<string, number>()
  for (const item of plan.items) {
    if (item.kind !== "key" || !item.source_workspace) continue
    const movable = item.selectable && !item.already_imported ? 1 : 0
    const moving = movable && selection.has(item.id) ? 1 : 0
    const from = item.source_workspace
    movableKeys.set(from, (movableKeys.get(from) ?? 0) + movable)
    movingKeys.set(from, (movingKeys.get(from) ?? 0) + moving)
  }
  const rows = plan.items.filter(
    (item) =>
      !pairedBudgetIds.has(item.id) &&
      !(item.workspace && movableKeys.get(item.workspace.name) === 0),
  )
  const rowGroup = new Map(
    rows.map((item) => [item.id, groupOf(item, budgetOfKey.get(item.id))]),
  )
  const [openGroups, setOpenGroups] = useState<ReadonlySet<Group>>(() => {
    const sizeOf = (group: Group) =>
      rows.filter((item) => rowGroup.get(item.id) === group).length
    const first = GROUPS.find(
      ({ group }) => SELECTABLE.has(group) && sizeOf(group) > 0,
    )
    return new Set(
      first && sizeOf(first.group) <= MAX_ROWS_OPEN_AT_START
        ? [first.group]
        : [],
    )
  })

  const usable = selectedSecrets(
    selection,
    usableSecrets(plan, secrets, acknowledged),
  )
  const counts = selectionCounts(plan, selection, usable)
  const importedKeyIds = new Set(
    plan.items
      .filter((item) => item.kind === "key" && item.already_imported)
      .map((item) => item.id),
  )
  const nothingNew = hasNothingNew(plan)
  const pasteableRows = plan.items.filter(isPasteable)
  const waitingAck = new Set(
    unacknowledgedRows(plan, selection, secrets, acknowledged).map(
      (item) => item.id,
    ),
  )
  const set = (next: Partial<ReviewChoices>) =>
    onChoicesChange((current) => ({ ...current, ...next }))
  const toggleGroup = (group: Group) => {
    const next = new Set(openGroups)
    if (!next.delete(group)) next.add(group)
    setOpenGroups(next)
  }
  const select = (id: string, isSelected: boolean) =>
    set({ selection: toggleItem(plan, selection, id, isSelected) })

  const outcome = outcomeLine(
    counts,
    workspaceName,
    turnsOnFallback(plan, fallback),
  )
  const headline =
    nothingNew && outcome === ""
      ? allImported(plan)
        ? "Everything here is already in Otari."
        : "Nothing can be created from this selection."
      : outcome || "Nothing selected yet."

  const reachable = plan.reachable_now
  const route = routeOf(plan, fallback)
  const connected = plan.fallback.connected_providers ?? []
  const notRead = notReadLine(plan.coverage)

  return (
    <>
      {applyError || rescanError ? (
        <DialogSection>
          <ImportErrorNotice
            error={applyError}
            phase="apply"
            noticeRef={refusalRef}
          />
          <ImportErrorNotice error={rescanError} />
        </DialogSection>
      ) : null}

      <DialogSection className="gap-1">
        {/* Under a refusal that needs a rescan, the outcome no longer holds. */}
        {needsRescan(applyError) ? null : (
          <h3 tabIndex={-1} className="text-title outline-none">
            {headline}
          </h3>
        )}
        <p className="text-caption">{foundLine(plan)}</p>
        {notRead ? <p className="text-caption">{notRead}</p> : null}
      </DialogSection>

      <DialogSection className="gap-3">
        <RoutingChoice
          plan={plan}
          choice={fallback}
          onChange={(next) =>
            onChoicesChange((current) => ({
              ...current,
              fallback:
                typeof next === "function" ? next(current.fallback) : next,
            }))
          }
          hasPastedProvider={Object.keys(usable).length > 0}
          canPasteProvider={pasteableRows.length > 0}
        />
        {route === "providers" &&
        plan.pricing_required &&
        reachable &&
        !reachable.priced ? (
          <InfoBanner tone="warning">
            {`${reachable.model} has no price, and Otari only serves priced models. Set one under `}
            <Link
              to="/organization/provider-keys"
              search={priceEditorSearch(editorId(reachable))}
              className={INLINE_LINK}
            >
              Providers
            </Link>
            {", or connect OpenRouter."}
          </InfoBanner>
        ) : null}
        {route === "providers" && connected.length > 0 ? (
          <p className="text-caption">
            {`Connected now: ${listed(connected.map(providerDisplayName))}.`}
          </p>
        ) : null}
      </DialogSection>

      {/* The rows carry their own 16px inset; 8px more lines their text up
          with the sections above. */}
      <div className="flex flex-col border-t border-border px-2 pb-2">
        {GROUPS.map(({ group, label }) => {
          const items = rows.filter((item) => rowGroup.get(item.id) === group)
          if (items.length === 0) return null
          // Rows, like the count beside the label: a key and its limit are one.
          // Only rows that can be chosen count, so a read-only row (an
          // OpenRouter workspace) never reads as left out.
          const choosable = items.filter((item) => item.selectable)
          const selectedCount = SELECTABLE.has(group)
            ? choosable.filter((item) => {
                const budget = budgetOfKey.get(item.id)
                return [item, ...(budget ? [budget] : [])].some((row) =>
                  isCreated(row, selection, usable),
                )
              }).length
            : 0
          const kinds = KINDS.filter(({ kind }) =>
            items.some((item) => item.kind === kind),
          )
          return (
            <div
              key={group}
              className="border-b border-border-subtle last:border-b-0"
            >
              <DisclosureRow
                label={
                  <>
                    {label}
                    <span className="font-normal text-subtle">
                      {group === "provider_keys"
                        ? ` (${formatNumber(items.length)}, optional)`
                        : ` (${formatNumber(items.length)})`}
                    </span>
                  </>
                }
                help={
                  group === "stays_behind" ? stayingNames(items) : undefined
                }
                trailing={
                  SELECTABLE.has(group) &&
                  group !== "provider_keys" &&
                  selectedCount < choosable.length ? (
                    <span className="text-caption">{`${formatNumber(selectedCount)} of ${formatNumber(choosable.length)}`}</span>
                  ) : undefined
                }
                isOpen={openGroups.has(group)}
                onToggle={() => toggleGroup(group)}
              >
                {/* Only an open group's rows are drawn: an account can hold
                    thousands, and hidden rows still cost every render. */}
                {openGroups.has(group) ? (
                  <div className="flex flex-col gap-3 px-4 pb-4 max-sm:px-2">
                    {kinds.map(({ kind, label: kindLabel }) => {
                      const kindRows = items.filter(
                        (item) => item.kind === kind,
                      )
                      return (
                        <div key={kind} className="flex flex-col">
                          {kinds.length > 1 ? (
                            <h4 className="text-overline pt-2">
                              {kindLabel}
                              <span className="text-subtle">{` (${formatNumber(kindRows.length)})`}</span>
                            </h4>
                          ) : null}
                          <ul className="flex flex-col">
                            {kindRows.map((item) => {
                              const budget = budgetOfKey.get(item.id)
                              return (
                                <PlanItemRow
                                  key={item.id}
                                  item={item}
                                  workspaceName={workspaceName}
                                  capsImportedKey={
                                    !item.already_imported &&
                                    importedKeyIds.has(
                                      item.budget?.key_item_id ?? "",
                                    )
                                  }
                                  budget={
                                    budget
                                      ? {
                                          item: budget,
                                          isSelected: selection.has(budget.id),
                                          onSelectedChange: (isSelected) =>
                                            select(budget.id, isSelected),
                                        }
                                      : undefined
                                  }
                                  isSelected={selection.has(item.id)}
                                  onSelectedChange={(isSelected) =>
                                    select(item.id, isSelected)
                                  }
                                  secret={secrets[item.id] ?? ""}
                                  onSecretChange={(secret) =>
                                    set({
                                      secrets: {
                                        ...secrets,
                                        [item.id]: secret,
                                      },
                                    })
                                  }
                                  movingKeyCount={
                                    item.workspace
                                      ? movingKeys.get(item.workspace.name)
                                      : undefined
                                  }
                                  needsAcknowledgement={waitingAck.has(item.id)}
                                  isAcknowledged={acknowledged.has(item.id)}
                                  onAcknowledgedChange={(isAcknowledged) => {
                                    const next = new Set(acknowledged)
                                    if (isAcknowledged) next.add(item.id)
                                    else next.delete(item.id)
                                    set({ acknowledged: next })
                                  }}
                                />
                              )
                            })}
                          </ul>
                        </div>
                      )
                    })}
                  </div>
                ) : null}
              </DisclosureRow>
            </div>
          )
        })}
      </div>
    </>
  )
}
