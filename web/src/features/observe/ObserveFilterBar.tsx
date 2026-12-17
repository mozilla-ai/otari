import { useMemo, useState } from "react"

import type { SummaryDimension, UsageFilters, UsageGroupRow } from "@/client"
import {
  type FilterChip,
  FilterChips,
} from "@/design-system/navigation/FilterChips"
import { FilterMultiComboBox } from "@/design-system/navigation/FilterMultiComboBox"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { STATUS_OPTIONS } from "@/features/activity/activityModel"
import { useMemberAttributionLabels } from "@/features/organization/attribution"
import { useTeamUsers } from "@/features/users/teamUsers"
import { userDisplay } from "@/features/users/userDisplay"
import { useUsageSummary } from "@/shared/api/usage"
import { providerDisplayName } from "@/shared/helpers/providers"
import { findPreset, localMidnightIso } from "@/shared/helpers/timeRange"
import { useUrlState } from "@/shared/helpers/urlState"
import {
  type ObserveView,
  rangesFor,
  statusApplies,
  windowFor,
} from "./observeSearch"
import { useObserveScope } from "./useObserveScope"
import { useViewWorkspace } from "./viewWorkspace"

// The pickers read these summaries. by_user and by_api_key carry each entity's
// display name, so naming an option costs nothing beyond the breakdown.
const MODEL_BREAKDOWN: SummaryDimension[] = ["model"]
const PROVIDER_BREAKDOWN: SummaryDimension[] = ["provider"]
const ENTITY_BREAKDOWNS: SummaryDimension[] = ["user", "api_key"]

const URL_DEFAULTS = {
  scope: "",
  range: "",
  start_date: "",
  end_date: "",
  status: "",
  model: "",
  user_id: "",
  api_key_id: "",
  provider: "",
  page: "0",
} as const

type Picker = "model" | "entity" | "provider"

const realGroups = (rows: UsageGroupRow[] | undefined) =>
  (rows ?? []).filter((group) => !group.is_other && group.key !== null)

const labelFrom = (
  options: { value: string; label: string }[],
  value: string,
) => options.find((option) => option.value === value)?.label ?? value

// The window select's own values for a window no preset names. Today is the
// caller's local day so far, offered on Usage, which buckets by day.
const TODAY = "today"
const CUSTOM = "custom"

/**
 * The filters every Overview tab reads under one name: the window, model, user,
 * API key and status. Their options come from the usage summary over the window the current
 * view shows, each picker's own filter left out so its list stays complete.
 * A filter the current view cannot apply stays visible and removable, marked as
 * not applied, rather than being dropped silently.
 */
export function ObserveFilterBar({
  view,
  usageAvailable = true,
}: {
  view: ObserveView
  // Where the usage surface is not published its summary is not there to read.
  usageAvailable?: boolean
}) {
  const url = useUrlState(URL_DEFAULTS)
  const memberLabels = useMemberAttributionLabels()
  const team = useTeamUsers()
  const workspaceId = useViewWorkspace() || undefined

  const status = url.get("status")
  const models = url.getAll("model")
  const { scope, userIds: users, isResolved, clearMine } = useObserveScope()
  const isMine = scope === "mine"
  const apiKeys = url.getAll("api_key_id")
  // Only the request log can filter on a provider, so only it offers one, and
  // a tab switch leaves it behind (it is not a shared key). A link that names
  // one elsewhere still shows it, marked as not applied.
  const offersProvider = view === "requests"
  const provider = url.get("provider")
  const appliedProvider = offersProvider ? provider : ""

  const range = url.get("range")
  const startParam = url.get("start_date")
  const endParam = url.get("end_date")
  // One reading of the clock per selection, so the query key holds between
  // renders. Under the request log's "All" this is a year (`windowFor`), so the
  // pickers offer what was used in the last 365 days, not all time.
  const win = useMemo(
    () =>
      windowFor(view, {
        range,
        start_date: startParam,
        end_date: endParam,
      }),
    [view, range, startParam, endParam],
  )

  const patch = (updates: Parameters<typeof url.patch>[0]) =>
    url.patch({ ...updates, page: 0 })

  const ranges = rangesFor(view)
  const midnight = localMidnightIso()
  const offersToday = view === "usage"
  const rangeValue =
    startParam || endParam
      ? offersToday && startParam === midnight && !endParam
        ? TODAY
        : CUSTOM
      : (findPreset(ranges.presets, range)?.key ?? ranges.defaultKey)
  const rangeOptions = [
    ...(offersToday ? [{ value: TODAY, label: "Today" }] : []),
    ...ranges.presets.map((preset) => ({
      value: preset.key,
      label: preset.label,
    })),
    // Shown only while it is the window: a dragged selection on the chart.
    ...(rangeValue === CUSTOM ? [{ value: CUSTOM, label: "Custom" }] : []),
  ]
  const pickRange = (value: string) => {
    if (value === CUSTOM) return
    patch(
      value === TODAY
        ? { range: "", start_date: localMidnightIso(), end_date: "" }
        : { range: value, start_date: "", end_date: "" },
    )
  }

  const applied = statusApplies(view, status)
  const base: UsageFilters = useMemo(
    () => ({
      workspace_id: workspaceId,
      start_date: win.start || undefined,
      end_date: win.end || undefined,
      status: applied && status ? status : undefined,
    }),
    [workspaceId, win, applied, status],
  )
  const modelFilters: UsageFilters = useMemo(
    () => ({
      ...base,
      user_id: users.length > 0 ? users : undefined,
      api_key_id: apiKeys.length > 0 ? apiKeys : undefined,
      provider: appliedProvider || undefined,
    }),
    [base, users, apiKeys, appliedProvider],
  )
  const providerFilters: UsageFilters = useMemo(
    () => ({
      ...base,
      model: models.length > 0 ? models : undefined,
      user_id: users.length > 0 ? users : undefined,
      api_key_id: apiKeys.length > 0 ? apiKeys : undefined,
    }),
    [base, models, users, apiKeys],
  )
  // Under Mine the key list narrows to the caller's own; otherwise the user
  // picker's own filter stays out so its list is complete.
  const entityFilters: UsageFilters = useMemo(
    () => ({
      ...base,
      model: models.length > 0 ? models : undefined,
      user_id: isMine && users.length > 0 ? users : undefined,
      provider: appliedProvider || undefined,
    }),
    [base, models, isMine, users, appliedProvider],
  )
  // Each picker's options are a full pass over the window, so they are read once
  // its menu first opens rather than on every visit. The entity summary is also
  // read while a user or key filter is applied, because its chip is labeled
  // from it.
  const [opened, setOpened] = useState<ReadonlySet<Picker>>(new Set())
  const open = (picker: Picker) => (isOpen: boolean) => {
    if (isOpen && !opened.has(picker))
      setOpened((was) => new Set(was).add(picker))
  }
  const canRead = usageAvailable && isResolved
  const modelSummary = useUsageSummary(
    modelFilters,
    "day",
    MODEL_BREAKDOWN,
    canRead && opened.has("model"),
  )
  // Alone on the roster, the window's own users decide whether the picker has
  // anyone to tell apart (a key acting for several end users, a member who has
  // left), so that one read is made up front.
  const asksWindowUsers = canRead && team.isResolved && !team.isTeam
  const entitySummary = useUsageSummary(
    entityFilters,
    "day",
    ENTITY_BREAKDOWNS,
    canRead &&
      (opened.has("entity") ||
        apiKeys.length > 0 ||
        (!isMine && users.length > 0) ||
        asksWindowUsers),
  )

  const modelOptions = realGroups(modelSummary.data?.by_model).map((group) => ({
    value: group.key as string,
    label: group.key as string,
  }))
  const providerSummary = useUsageSummary(
    providerFilters,
    "day",
    PROVIDER_BREAKDOWN,
    canRead && offersProvider && opened.has("provider"),
  )
  const providerIds = realGroups(providerSummary.data?.by_provider).map(
    (group) => group.key as string,
  )
  // A provider a link names keeps its own option, by name, even when the
  // window holds none of its requests.
  const providerOptions = [
    { value: "", label: "Any provider" },
    ...(provider && !providerIds.includes(provider) ? [provider] : [])
      .concat(providerIds)
      .map((id) => ({ value: id, label: providerDisplayName(id) })),
  ]
  // Name first, id in parentheses: the id is what the filter submits, and two
  // people can share a name.
  const userOptions = realGroups(entitySummary.data?.by_user).map((group) => {
    const name = userDisplay(group.key as string, group.label, memberLabels)
    return {
      value: group.key as string,
      label: name.id ? `${name.label} (${name.id})` : name.label,
    }
  })
  const keyOptions = realGroups(entitySummary.data?.by_api_key).map(
    (group) => ({
      value: group.key as string,
      label: group.label ?? `${(group.key as string).slice(0, 8)}…`,
    }),
  )

  const valueChips = (
    dimension: string,
    label: string,
    param: "model" | "user_id" | "api_key_id",
    values: string[],
    display: (value: string) => string,
  ): FilterChip[] =>
    values.map((value) => ({
      key: `${dimension}:${value}`,
      label,
      value: display(value),
      // Several chips share a dimension, so the value has to be part of the name.
      clearLabel: `Remove ${label} filter ${display(value)}`,
      onClear: () =>
        patch({ [param]: values.filter((picked) => picked !== value) }),
    }))
  const chips: FilterChip[] = [
    ...(status
      ? [
          {
            key: "status",
            label: "Status",
            value: applied
              ? labelFrom(STATUS_OPTIONS, status)
              : `${status} (not applied to ${view})`,
            onClear: () => patch({ status: "" }),
          },
        ]
      : []),
    ...(isMine
      ? [
          {
            key: "mine",
            label: "User",
            value: "You",
            onClear: clearMine,
          },
        ]
      : valueChips("user", "User", "user_id", users, (value) =>
          labelFrom(userOptions, value),
        )),
    ...valueChips("model", "Model", "model", models, (value) => value),
    ...valueChips("key", "API key", "api_key_id", apiKeys, (value) =>
      labelFrom(keyOptions, value),
    ),
    ...(provider
      ? [
          {
            key: "provider",
            label: "Provider",
            value: offersProvider
              ? providerDisplayName(provider)
              : `${providerDisplayName(provider)} (not applied to ${view})`,
            onClear: () => patch({ provider: "" }),
          },
        ]
      : []),
  ]

  // While what decides the User picker is unread the bar is drawn with it but
  // not shown, so a bar is never seen with a picker that then goes.
  const isWindowUsersFailed =
    entitySummary.data === undefined &&
    (entitySummary.errorUpdateCount > 0 || entitySummary.failureCount > 0)
  const isWindowUsersPending =
    asksWindowUsers && entitySummary.data === undefined && !isWindowUsersFailed
  const isHeld = !team.isResolved || isWindowUsersPending
  const offersUsers =
    team.isTeam ||
    isHeld ||
    isWindowUsersFailed ||
    team.hasOthers(
      realGroups(entitySummary.data?.by_user).map((group) => group.key),
    )
  return (
    <div
      className={isHeld ? "invisible pb-3" : "pb-3"}
      aria-hidden={isHeld || undefined}
      inert={isHeld}
    >
      <FilterChips
        alwaysOpen
        chips={chips}
        onClearAll={() =>
          patch({
            scope: "",
            status: "",
            model: [],
            user_id: [],
            api_key_id: [],
            provider: "",
          })
        }
      >
        <FilterSelect
          label="Time range"
          value={rangeValue}
          onChange={pickRange}
          options={rangeOptions}
        />
        {/* Usage reads no status, so the select would do nothing there. */}
        {view === "usage" ? null : (
          <FilterSelect
            label="Status"
            value={status}
            onChange={(value) => patch({ status: value })}
            options={STATUS_OPTIONS}
          />
        )}
        {/* allowsCustom on all three: the options are the in-window top spenders
          (a breakdown capped at 100), so an entity below that rank, or with no
          traffic in the window, is not offered. Enter commits a pasted id. */}
        <FilterMultiComboBox
          label="API key"
          values={apiKeys}
          onChange={(values) => patch({ api_key_id: values })}
          allowsCustom
          placeholder="All keys"
          options={keyOptions}
          isLoading={entitySummary.isLoading}
          onOpenChange={open("entity")}
        />
        {isMine || !offersUsers ? null : (
          <FilterMultiComboBox
            label="User"
            values={users}
            onChange={(values) => patch({ user_id: values })}
            allowsCustom
            placeholder="All users"
            options={userOptions}
            isLoading={entitySummary.isLoading}
            onOpenChange={open("entity")}
          />
        )}
        <FilterMultiComboBox
          label="Model"
          values={models}
          onChange={(values) => patch({ model: values })}
          allowsCustom
          placeholder="Any model"
          options={modelOptions}
          isLoading={modelSummary.isLoading}
          onOpenChange={open("model")}
        />
        {offersProvider ? (
          <FilterSelect
            label="Provider"
            value={provider}
            onChange={(value) => patch({ provider: value })}
            options={providerOptions}
            onOpenChange={open("provider")}
            isLoading={providerSummary.isLoading}
          />
        ) : null}
      </FilterChips>
    </div>
  )
}
