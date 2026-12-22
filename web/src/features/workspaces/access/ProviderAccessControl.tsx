import { useEffect, useId, useRef, useState } from "react"

import { Button } from "@/design-system/actions/Button"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { SettingRow } from "@/design-system/layout/SettingRow"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { FilterListRow } from "@/features/workspaces/access/FilterListRow"
import { ProviderFilterDialog } from "@/features/workspaces/access/ProviderFilterDialog"
import {
  type FilterScope,
  inheritedFilters,
  previewScope,
  useScopedProviderFilters,
  useSetScopedProviderFilters,
} from "@/features/workspaces/access/providerFilterScope"
import {
  countOf,
  type FilterKind,
  type FilterSide,
  filterOptions,
  filterPayload,
  foldName,
  hasFilters,
  labelOf,
  listField,
  listOf,
  mixedFilters,
  modeHasItems,
  modeSwitchWarning,
  type RestrictionMode,
  refusesEverything,
  restrictionMode,
  type StoredFilters,
  storedFilters,
  withList,
} from "@/features/workspaces/access/providerFilters"
import {
  readProviderFilterPreview,
  useProviderFilterPreview,
} from "@/shared/api/models"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"

type RowCopy = { label: string; help: string; emptyText: string }

function rowCopy(
  scope: FilterScope,
  kind: FilterKind,
  side: FilterSide,
): RowCopy {
  const served =
    scope.kind === "organization" ? "your organization" : "this workspace"
  const rows: Record<FilterKind, Record<FilterSide, RowCopy>> = {
    providers: {
      allowed: {
        label: "Allowed Providers",
        help: `Only these providers serve ${served}. A provider added later stays off until you add it.`,
        emptyText: "All providers",
      },
      blocked: {
        label: "Blocked Providers",
        help: "Never use these providers, even through your own keys.",
        emptyText: "None",
      },
    },
    vendors: {
      allowed: {
        label: "Allowed Model Makers",
        help: "Only call models these companies built.",
        emptyText: "All model makers",
      },
      blocked: {
        label: "Blocked Model Makers",
        help: "Never call models these companies built, on any provider.",
        emptyText: "None",
      },
    },
  }
  return rows[kind][side]
}

/** The organization's lists of one kind, as the lines shown under a workspace's row. */
function inheritedLists(
  inherited: StoredFilters | undefined,
  kind: FilterKind,
) {
  if (inherited === undefined) return []
  return [
    {
      label: "Your organization only allows",
      names: listOf(inherited, kind, "allowed"),
    },
    {
      label: "Blocked by your organization",
      names: listOf(inherited, kind, "blocked"),
    },
  ].filter((list) => list.names.length > 0)
}

const MODE_OPTIONS = [
  { value: "allow_all_except", label: "Allow all except…" },
  { value: "only_allow", label: "Only allow…" },
]

const MODE_HELP: Record<
  FilterScope["kind"],
  Record<RestrictionMode, string>
> = {
  organization: {
    allow_all_except:
      "Block the providers and model makers you list. Everything else stays available.",
    only_allow: "Only the providers and model makers you list stay available.",
  },
  workspace: {
    allow_all_except:
      "Block the providers and model makers you list. Everything else your organization allows stays available.",
    only_allow: "Only the providers and model makers you list stay available.",
  },
}

type Removal = {
  kind: FilterKind
  side: FilterSide
  next: string[]
  total: number
}

type OpenList = { kind: FilterKind; side: FilterSide }

type AccessProps = { scope: FilterScope; canManage: boolean }

/**
 * The "Model & provider access" lists of an organization or of one workspace.
 * It reads and saves on its own, so a page only has to say whose lists these
 * are and whether the caller may change them.
 */
export function ProviderAccessControl(props: AccessProps) {
  // Keyed by scope, so no draft or chosen mode carries to another workspace.
  return (
    <ScopedAccess
      key={props.scope.kind === "workspace" ? props.scope.workspaceId : "org"}
      {...props}
    />
  )
}

function ScopedAccess(props: AccessProps) {
  const policy = useScopedProviderFilters(props.scope)
  // Above the keyed editor, so a refused save is still said once the refetch
  // it causes has replaced the lists.
  const setFilters = useSetScopedProviderFilters(props.scope)
  const [emptyMode, setEmptyMode] =
    useState<RestrictionMode>("allow_all_except")
  // A refreshed list invalidates open drafts and pending confirmations.
  return (
    <ProviderAccessEditor
      key={policy.data?.version ?? JSON.stringify(storedFilters(policy.data))}
      {...props}
      policy={policy}
      setFilters={setFilters}
      emptyMode={emptyMode}
      setEmptyMode={setEmptyMode}
    />
  )
}

function ProviderAccessEditor({
  scope,
  canManage,
  policy,
  setFilters,
  emptyMode,
  setEmptyMode,
}: AccessProps & {
  policy: ReturnType<typeof useScopedProviderFilters>
  setFilters: ReturnType<typeof useSetScopedProviderFilters>
  emptyMode: RestrictionMode
  setEmptyMode: (mode: RestrictionMode) => void
}) {
  const titleId = useId()
  const inherited = inheritedFilters(policy.data)
  const stored = storedFilters(policy.data)
  const mode = hasFilters(stored) ? restrictionMode(stored) : emptyMode
  const mixed = mixedFilters(stored)
  const expected_version = policy.data?.version ?? undefined
  const [checking, setChecking] = useState(false)
  const removal = useRef<AbortController | null>(null)
  useEffect(() => () => removal.current?.abort(), [])
  // Names a chip by what the catalog calls it; the stored name stands in
  // until it answers, or where it cannot.
  const preview = useProviderFilterPreview(
    { ...filterPayload(mode, stored, stored), ...previewScope(scope) },
    canManage && policy.data !== undefined,
    inherited,
  )
  const { recordEvent } = useTelemetry()
  const [open, setOpen] = useState<OpenList>()
  const [opening, setOpening] = useState(0)
  const [refusing, setRefusing] = useState<Removal>()
  const [switchingTo, setSwitchingTo] = useState<RestrictionMode>()
  const isLoading = policy.isPending && !policy.data
  const isUnread = !policy.data
  const isDisabled = isUnread || checking || setFilters.isPending

  const save = (
    nextStored: StoredFilters,
    field: keyof StoredFilters,
    count: number,
  ) =>
    setFilters.mutate(
      { ...filterPayload(mode, nextStored, stored), expected_version },
      {
        onSuccess: () =>
          recordEvent(TELEMETRY_EVENTS.PROVIDER_FILTERS_SAVED, {
            list: field,
            count,
          }),
      },
    )

  const changeMode = (value: string) => {
    const next: RestrictionMode =
      value === "only_allow" ? "only_allow" : "allow_all_except"
    if (next === mode) return
    if (modeHasItems(mode, stored)) setSwitchingTo(next)
    else setEmptyMode(next)
  }

  const clearAndSwitch = (next: RestrictionMode) => {
    const previous = mode
    setEmptyMode(next)
    const nextCount =
      next === "only_allow"
        ? (stored.allowed_providers?.length ?? 0) +
          (stored.allowed_vendors?.length ?? 0)
        : stored.blocked_providers.length + stored.blocked_vendors.length
    setFilters.mutate(
      { ...filterPayload(next, stored), expected_version },
      {
        onSuccess: () =>
          recordEvent(TELEMETRY_EVENTS.PROVIDER_FILTERS_SAVED, {
            list:
              next === "only_allow" ? "allowed_providers" : "blocked_providers",
            count: nextCount,
          }),
        onError: () => setEmptyMode(previous),
      },
    )
  }

  const row = (kind: FilterKind, side: FilterSide) => {
    const names = listOf(stored, kind, side)
    const options = filterOptions(preview.data, kind, names)
    return (
      <FilterListRow
        key={`${kind}:${side}`}
        {...rowCopy(scope, kind, side)}
        inherited={
          // Once per kind, where a mixed policy shows both of its rows.
          mixed && side === "blocked" ? [] : inheritedLists(inherited, kind)
        }
        names={names}
        labelOf={(name) => labelOf(options, kind, name)}
        isLoading={isLoading}
        isUnread={isUnread}
        isEditable={canManage}
        isDisabled={isDisabled}
        onAdd={() => {
          setFilters.reset()
          setOpening((n) => n + 1)
          setOpen({ kind, side })
        }}
        onRemove={async (name) => {
          const field = listField(kind, side)
          const next = names.filter(
            (entry) => foldName(entry) !== foldName(name),
          )
          const nextStored = withList(stored, kind, side, next)
          // Only a shorter allow list can take models away. A failed count
          // saves anyway: the gateway enforces whatever is stored.
          if (side === "allowed" && next.length > 0) {
            if (removal.current) return
            const controller = new AbortController()
            removal.current = controller
            setChecking(true)
            const answer = await readProviderFilterPreview(
              {
                ...filterPayload(mode, nextStored, stored),
                ...previewScope(scope),
              },
              controller.signal,
            )
              .catch(() => undefined)
              .finally(() => {
                removal.current = null
                setChecking(false)
              })
            if (controller.signal.aborted) return
            if (answer && refusesEverything(answer)) {
              setRefusing({
                kind,
                side,
                next,
                total: answer.total_models,
              })
              return
            }
          }
          save(nextStored, field, next.length)
        }}
      />
    )
  }

  const loadFailed =
    policy.isError && !policy.data ? (
      <InfoBanner tone="warning">
        Couldn't load this {scope.kind}'s provider access. Requests still follow
        the saved filters.{" "}
        <Button
          size="sm"
          variant="ghost"
          className="align-baseline"
          onPress={() => void policy.refetch()}
        >
          Retry
        </Button>
      </InfoBanner>
    ) : null

  // A workspace's page or tab already carries this title.
  const isNamedByPage = scope.kind === "workspace"

  const activeSides: [FilterKind, FilterSide][] = mixed
    ? [
        ["providers", "allowed"],
        ["vendors", "allowed"],
        ["providers", "blocked"],
        ["vendors", "blocked"],
      ]
    : mode === "only_allow"
      ? [
          ["providers", "allowed"],
          ["vendors", "allowed"],
        ]
      : [
          ["providers", "blocked"],
          ["vendors", "blocked"],
        ]

  return (
    <section
      aria-labelledby={isNamedByPage ? undefined : titleId}
      className="flex flex-col gap-3"
    >
      <div className="flex flex-col gap-1">
        {isNamedByPage ? null : (
          <h2 id={titleId} className="text-title">
            Model &amp; provider access
          </h2>
        )}
        <p className="max-w-prose text-sm text-muted">
          Control which model providers and model makers{" "}
          {scope.kind === "organization"
            ? "your organization"
            : "this workspace"}{" "}
          can use.
        </p>
      </div>
      {loadFailed}
      <ErrorBanner error={setFilters.error} />
      <SettingsGroup isBounded>
        {mixed ? (
          <InfoBanner>
            Both allowed and blocked lists apply. Clear one side to switch
            modes.
          </InfoBanner>
        ) : (
          <SettingRow
            label="Restriction mode"
            help={MODE_HELP[scope.kind][mode]}
            control={
              <FilterSelect
                ariaLabel="Restriction mode"
                value={mode}
                onChange={changeMode}
                options={MODE_OPTIONS}
                disabled={!canManage || isDisabled || isLoading}
                fullWidth
              />
            }
          />
        )}
        {activeSides.map(([kind, side]) => row(kind, side))}
      </SettingsGroup>
      <ConfirmDialog
        isOpen={refusing !== undefined}
        onOpenChange={(isOpen) => {
          if (!isOpen) setRefusing(undefined)
        }}
        heading="Refuse every model?"
        body={`With these filters ${scope.name} keeps none of its ${countOf(refusing?.total ?? 0, "model")}, so every request it sends is refused until the filters change.`}
        confirmLabel="Save and refuse every model"
        isPending={false}
        onConfirm={() => {
          if (refusing) {
            save(
              withList(stored, refusing.kind, refusing.side, refusing.next),
              listField(refusing.kind, refusing.side),
              refusing.next.length,
            )
          }
          setRefusing(undefined)
        }}
      />
      <ConfirmDialog
        isOpen={switchingTo !== undefined}
        onOpenChange={(isOpen) => {
          if (!isOpen) setSwitchingTo(undefined)
        }}
        heading="Switch mode and clear your lists?"
        body={modeSwitchWarning(mode, stored, scope.kind)}
        confirmLabel="Clear and switch"
        isPending={false}
        onConfirm={() => {
          if (switchingTo) clearAndSwitch(switchingTo)
          setSwitchingTo(undefined)
        }}
      />
      {open ? (
        <ProviderFilterDialog
          key={`${open.kind}:${open.side}:${opening}`}
          isOpen
          onClose={() => setOpen(undefined)}
          scope={scope}
          inherited={inherited}
          version={expected_version}
          mode={mode}
          kind={open.kind}
          side={open.side}
          stored={stored}
          save={setFilters}
        />
      ) : null}
    </section>
  )
}
