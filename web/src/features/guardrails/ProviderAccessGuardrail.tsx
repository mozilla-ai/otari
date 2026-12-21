import { useEffect, useRef, useState } from "react"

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
import {
  useOrganizationProviderFilters,
  useSetOrganizationProviderFilters,
} from "@/shared/api/organizations"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"

const ROWS: Record<
  FilterKind,
  Record<FilterSide, { label: string; help: string; emptyText: string }>
> = {
  providers: {
    allowed: {
      label: "Allowed Providers",
      help: "Only these providers serve your organization. A provider added later stays off until you add it.",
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

const MODE_OPTIONS = [
  { value: "allow_all_except", label: "Allow all except…" },
  { value: "only_allow", label: "Only allow…" },
]

const MODE_HELP: Record<RestrictionMode, string> = {
  allow_all_except:
    "Block the providers and model makers you list. Everything else stays available.",
  only_allow: "Only the providers and model makers you list stay available.",
}

type Removal = {
  kind: FilterKind
  side: FilterSide
  next: string[]
  total: number
}

type OpenList = { kind: FilterKind; side: FilterSide }

type AccessProps = { organizationName: string; canManage: boolean }

export function ProviderAccessGuardrail(props: AccessProps) {
  const policy = useOrganizationProviderFilters()
  const [emptyMode, setEmptyMode] =
    useState<RestrictionMode>("allow_all_except")
  // A refreshed list invalidates open drafts and pending confirmations.
  return (
    <ProviderAccessEditor
      key={policy.data?.version ?? JSON.stringify(storedFilters(policy.data))}
      {...props}
      policy={policy}
      emptyMode={emptyMode}
      setEmptyMode={setEmptyMode}
    />
  )
}

function ProviderAccessEditor({
  organizationName,
  canManage,
  policy,
  emptyMode,
  setEmptyMode,
}: AccessProps & {
  policy: ReturnType<typeof useOrganizationProviderFilters>
  emptyMode: RestrictionMode
  setEmptyMode: (mode: RestrictionMode) => void
}) {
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
    filterPayload(mode, stored, stored),
    policy.data !== undefined,
  )
  const setFilters = useSetOrganizationProviderFilters()
  const { recordEvent } = useTelemetry()
  const [open, setOpen] = useState<OpenList>()
  const [opening, setOpening] = useState(0)
  const [refusing, setRefusing] = useState<Removal>()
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
    const previous = mode
    setEmptyMode(next)
    if (!modeHasItems(previous, stored)) return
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
        {...ROWS[kind][side]}
        names={names}
        labelOf={(name) => labelOf(options, kind, name)}
        isLoading={isLoading}
        isUnread={isUnread}
        isEditable={canManage}
        isDisabled={isDisabled}
        onAdd={() => {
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
              filterPayload(mode, nextStored, stored),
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
        Couldn't load this organization's provider access. Requests still follow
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
      aria-labelledby="model-provider-access-title"
      className="flex flex-col gap-3"
    >
      <div className="flex flex-col gap-1">
        <h2 id="model-provider-access-title" className="text-title">
          Model &amp; provider access
        </h2>
        <p className="max-w-prose text-sm text-muted">
          Control which model providers and model makers your organization can
          use.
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
            help={MODE_HELP[mode]}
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
        body={`With these filters ${organizationName} keeps none of its ${countOf(refusing?.total ?? 0, "model")}, so every request it sends is refused until the filters change.`}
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
      {open ? (
        <ProviderFilterDialog
          key={`${open.kind}:${open.side}:${opening}`}
          isOpen
          onClose={() => setOpen(undefined)}
          organizationName={organizationName}
          version={expected_version}
          mode={mode}
          kind={open.kind}
          side={open.side}
          stored={stored}
        />
      ) : null}
    </section>
  )
}
