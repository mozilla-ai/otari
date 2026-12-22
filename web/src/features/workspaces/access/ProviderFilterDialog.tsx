import { useState } from "react"

import { Button } from "@/design-system/actions/Button"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { SearchField } from "@/design-system/forms/SearchField"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { Dot } from "@/design-system/indicators/Dot"
import { FilterChip } from "@/features/workspaces/access/FilterChip"
import {
  type FilterScope,
  isInheritedBlock,
  previewScope,
  type useSetScopedProviderFilters,
} from "@/features/workspaces/access/providerFilterScope"
import {
  CHIP_LIMIT,
  countOf,
  type FilterKind,
  type FilterOption,
  type FilterSide,
  filterOptions,
  filterPayload,
  foldName,
  impactLine,
  keysTurnedOff,
  labelOf,
  listField,
  listOf,
  matchesSearch,
  namedList,
  type RestrictionMode,
  refusesEverything,
  type StoredFilters,
  withList,
} from "@/features/workspaces/access/providerFilters"
import { useProviderFilterPreview } from "@/shared/api/models"
import { providerDisplayName } from "@/shared/helpers/providers"
import { useDebounced } from "@/shared/hooks/useDebounced"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"

const COPY: Record<
  FilterKind,
  Record<
    FilterSide,
    { title: string; description: (name: string) => string }
  > & {
    singular: string
    alreadyOn: Record<FilterSide, string>
    listLabel: string
    noneYet: string
    noMatch: (query: string, scope: FilterScope["kind"]) => [string, string]
  }
> = {
  providers: {
    allowed: {
      title: "Allowed Providers",
      description: (name) =>
        `Only these providers serve ${name}. Leave the list empty to allow every provider.`,
    },
    blocked: {
      title: "Blocked Providers",
      description: (name) =>
        `${name} never uses these providers, even through your own keys.`,
    },
    singular: "provider",
    alreadyOn: { allowed: "Already allowed", blocked: "Already blocked" },
    listLabel: "Providers",
    noneYet: "No providers to choose yet. Add a key under Providers.",
    noMatch: (query) => [
      `No provider matches "${query}".`,
      `The list holds this deployment's hosted providers and the providers of your keys. To use ${providerDisplayName(query)}, add a key under Providers.`,
    ],
  },
  vendors: {
    allowed: {
      title: "Allowed Model Makers",
      description: (name) =>
        `${name} only calls models these companies built. Leave the list empty to allow every maker.`,
    },
    blocked: {
      title: "Blocked Model Makers",
      description: (name) =>
        `${name} never calls models these companies built, on any provider.`,
    },
    singular: "model maker",
    alreadyOn: { allowed: "Already allowed", blocked: "Already blocked" },
    listLabel: "Model Makers",
    noneYet: "No model makers to choose yet. Add a key under Providers.",
    noMatch: (query, scope) => [
      `No model maker matches "${query}".`,
      `The list holds the makers of every model this ${scope} reaches.`,
    ],
  },
}

/** The heading a provider option is listed under, by who pays for it here. */
function sourceGroup(option: FilterOption): string {
  if (option.sources.includes("hosted")) return "Hosted"
  if (option.sources.includes("own_key")) return "Your keys"
  if (option.sources.includes("configured")) return "Configured"
  return "No longer offered"
}

const GROUP_ORDER = ["Hosted", "Your keys", "Configured", "No longer offered"]

function grouped(
  options: readonly FilterOption[],
  kind: FilterKind,
): { heading: string | null; options: FilterOption[] }[] {
  if (kind === "vendors") return [{ heading: null, options: [...options] }]
  return GROUP_ORDER.map((heading) => ({
    heading,
    options: options.filter((option) => sourceGroup(option) === heading),
  })).filter((group) => group.options.length > 0)
}

/**
 * One filter list, edited as a whole: pick providers (or model makers) from
 * what the organization reaches, see what the draft keeps, and save it.
 *
 * Mounted per open and keyed by its caller, so the draft, the search and the
 * save's error start fresh each time. A name on the other list of the same
 * kind is shown but cannot be picked, since the gateway refuses a name on both.
 */
export function ProviderFilterDialog({
  isOpen,
  onClose,
  scope,
  inherited,
  mode,
  version,
  kind,
  side,
  stored,
  save,
}: {
  isOpen: boolean
  onClose: () => void
  scope: FilterScope
  /** The organization's lists, where these are a workspace's. */
  inherited?: StoredFilters
  version?: string
  mode: RestrictionMode
  kind: FilterKind
  side: FilterSide
  stored: StoredFilters
  /** The control's own write, so its refusal outlives this dialog. */
  save: ReturnType<typeof useSetScopedProviderFilters>
}) {
  const copy = COPY[kind]
  const field = listField(kind, side)
  const otherSide: FilterSide = side === "allowed" ? "blocked" : "allowed"
  const saved = listOf(stored, kind, side)
  const other = listOf(stored, kind, otherSide)
  const [draft, setDraft] = useState<string[]>(saved)
  const [query, setQuery] = useState("")
  const [isConfirming, setConfirming] = useState(false)
  const { recordEvent } = useTelemetry()
  const { isDirty } = useDirtySnapshot([...new Set(draft.map(foldName))].sort())

  const draftKey = JSON.stringify([...draft].sort())
  const counted = useDebounced(draftKey, 250)
  const countedDraft: string[] = JSON.parse(counted)
  const preview = useProviderFilterPreview(
    {
      ...filterPayload(
        mode,
        withList(stored, kind, side, countedDraft),
        stored,
      ),
      ...previewScope(scope),
    },
    true,
    inherited,
  )
  // The count answers this draft only once the debounce has settled on it and
  // the read for it has landed; until then a fast Save waits rather than
  // trusting a count for an earlier draft.
  const isCurrent =
    counted === draftKey && !preview.isPlaceholderData && preview.isSuccess
  // Held while uncounted, a failed count included: without it, a draft that
  // keeps no model would save without being asked about.
  const isCounting = !isCurrent

  const options = filterOptions(preview.data, kind, [...saved, ...other])
  const otherFolded = new Set(other.map(foldName))
  const picked = new Set(draft.map(foldName))
  const needle = query.trim()
  const shown = options.filter((option) =>
    matchesSearch(needle, option.label, option.name),
  )
  const isAbove = (option: FilterOption) =>
    isInheritedBlock(
      inherited,
      kind,
      option.name,
      // Only a key also answers to its provider type.
      ...(option.providerType && option.sources.every((by) => by === "own_key")
        ? [option.providerType]
        : []),
    )
  const turnedOff =
    kind === "providers" && side === "allowed"
      ? keysTurnedOff(
          options.filter((option) => !isAbove(option)),
          draft,
        )
      : []
  const hasNoChoices =
    preview.isSuccess && !preview.isPlaceholderData && options.length === 0
  const refusesAll =
    isCurrent && preview.data && refusesEverything(preview.data)

  const toggle = (name: string, isOn: boolean) =>
    setDraft((current) =>
      isOn
        ? [...current, name]
        : current.filter((entry) => foldName(entry) !== foldName(name)),
    )

  const commit = () => {
    const names = [...new Set(draft.map(foldName))]
    if (save.isPending) return
    save.mutate(
      {
        ...filterPayload(mode, withList(stored, kind, side, names), stored),
        expected_version: version,
      },
      {
        onSuccess: () => {
          recordEvent(TELEMETRY_EVENTS.PROVIDER_FILTERS_SAVED, {
            list: field,
            count: names.length,
            ...(isCurrent && preview.data
              ? {
                  kept_models: preview.data.kept_models,
                  total_models: preview.data.total_models,
                }
              : {}),
          })
          onClose()
        },
      },
    )
  }

  const submitLabel = refusesAll
    ? "Save and refuse every model"
    : draft.length > 0
      ? `Save ${countOf(draft.length, copy.singular)}`
      : "Save"
  const alreadyOn = copy.alreadyOn[otherSide]

  return (
    <>
      <FormDialog
        isOpen={isOpen}
        onOpenChange={(open) => {
          if (!open) onClose()
        }}
        size="lg"
        title={copy[side].title}
        description={copy[side].description(scope.name)}
        submitLabel={submitLabel}
        onSubmit={() => (refusesAll ? setConfirming(true) : commit())}
        isPending={save.isPending}
        error={save.error}
        isDirty={isDirty}
        hideSubmit={hasNoChoices}
        isSubmitDisabled={!isDirty || isCounting}
        footerNotice={
          hasNoChoices ? undefined : preview.isError ? (
            <p className="flex flex-wrap items-baseline gap-x-2">
              Couldn't count the models these filters keep, so they can't be
              saved yet.
              <Button
                size="sm"
                variant="ghost"
                onPress={() => void preview.refetch()}
              >
                Retry
              </Button>
            </p>
          ) : preview.data ? (
            <p
              role="status"
              className={`flex items-start gap-3 ${isCurrent ? "" : "text-subtle"}`}
            >
              {preview.data.kept_models < preview.data.total_models ? (
                <Dot className="mt-2 bg-danger" />
              ) : null}
              <span>
                {impactLine(
                  preview.data.kept_models,
                  preview.data.total_models,
                  scope.name,
                )}
              </span>
            </p>
          ) : (
            <p role="status">Counting models…</p>
          )
        }
      >
        {hasNoChoices ? (
          <EmptyMessage>{copy.noneYet}</EmptyMessage>
        ) : (
          <div inert={save.isPending} className="flex flex-col gap-3">
            <SearchField
              label={`Search ${copy.listLabel.toLowerCase()}`}
              placeholder={`Search ${copy.listLabel.toLowerCase()}`}
              value={query}
              onChange={setQuery}
            />
            {draft.length > CHIP_LIMIT ? (
              <p className="flex flex-wrap items-center gap-x-2 text-sm text-muted">
                {countOf(draft.length, "selected", "selected")}
                <span aria-hidden="true">·</span>
                <Button
                  size="sm"
                  variant="ghost"
                  isDisabled={save.isPending}
                  onPress={() => setDraft([])}
                >
                  Clear
                </Button>
              </p>
            ) : draft.length > 0 ? (
              <ul
                aria-label={`Selected ${copy.listLabel.toLowerCase()}`}
                className="flex flex-wrap gap-x-4 gap-y-1 pointer-coarse:gap-y-5"
              >
                {draft.map((name) => (
                  <li key={foldName(name)} className="min-w-0 max-w-full">
                    <FilterChip
                      label={labelOf(options, kind, name)}
                      isDisabled={save.isPending}
                      onRemove={() => toggle(name, false)}
                    />
                  </li>
                ))}
              </ul>
            ) : null}
            {turnedOff.length > 0 ? (
              <p role="status" className="text-caption text-warning">
                {`This turns off your ${turnedOff.length === 1 ? "key" : "keys"} ${namedList(turnedOff, 3)}. Add ${turnedOff.length === 1 ? "it" : "them"} to keep ${turnedOff.length === 1 ? "it" : "them"} serving ${scope.name}.`}
              </p>
            ) : null}
            {preview.isPending ? (
              <p className="text-caption">
                Loading {copy.listLabel.toLowerCase()}…
              </p>
            ) : shown.length === 0 && needle ? (
              <div className="flex flex-col gap-1 border border-border px-4 py-4">
                <p className="text-body">
                  {copy.noMatch(query.trim(), scope.kind)[0]}
                </p>
                <p className="text-caption text-subtle">
                  {copy.noMatch(query.trim(), scope.kind)[1]}
                </p>
              </div>
            ) : (
              <fieldset
                aria-label={copy.listLabel}
                className="flex min-w-0 flex-col border border-border"
              >
                {grouped(shown, kind).map((group) => (
                  <div
                    key={group.heading ?? "all"}
                    className="flex flex-col border-border-subtle not-first:border-t"
                  >
                    {group.heading ? (
                      <p className="px-3 pt-3 pb-1 text-overline">
                        {group.heading}
                      </p>
                    ) : null}
                    <ul className="flex flex-col">
                      {group.options.map((option) => {
                        const isTaken = otherFolded.has(foldName(option.name))
                        const isPicked = picked.has(foldName(option.name))
                        // A name picked before the organization blocked it
                        // can still be unticked.
                        const isBlockedAbove = isAbove(option)
                        const reason = isBlockedAbove
                          ? "Blocked by your organization"
                          : isTaken
                            ? alreadyOn
                            : ""
                        return (
                          <li
                            key={option.name}
                            className="flex min-h-11 items-center justify-between gap-3 px-3 md:min-h-9"
                          >
                            <Checkbox
                              isSelected={isPicked}
                              isDisabled={
                                isTaken ||
                                (isBlockedAbove && !isPicked) ||
                                save.isPending
                              }
                              ariaLabel={
                                reason
                                  ? `${option.label}, ${reason.toLowerCase()}`
                                  : undefined
                              }
                              onChange={(isOn) => toggle(option.name, isOn)}
                              className="min-w-0"
                            >
                              <span className="min-w-0 break-words">
                                {option.label}
                              </span>
                            </Checkbox>
                            <span
                              className={
                                isBlockedAbove
                                  ? "text-right text-caption"
                                  : "shrink-0 text-mono-caption text-subtle"
                              }
                            >
                              {reason
                                ? reason
                                : option.modelCount === null
                                  ? ""
                                  : countOf(option.modelCount, "model")}
                            </span>
                          </li>
                        )
                      })}
                    </ul>
                  </div>
                ))}
              </fieldset>
            )}
          </div>
        )}
      </FormDialog>
      <ConfirmDialog
        isOpen={isConfirming}
        onOpenChange={setConfirming}
        heading="Refuse every model?"
        body={`With these filters ${scope.name} keeps none of its ${countOf(preview.data?.total_models ?? 0, "model")}, so every request it sends is refused until the filters change.`}
        confirmLabel="Save and refuse every model"
        isPending={save.isPending}
        onConfirm={() => {
          setConfirming(false)
          commit()
        }}
      />
    </>
  )
}
