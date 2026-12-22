import { useState } from "react"
import { Button } from "react-aria-components"

import { Chip } from "@/design-system/indicators/Chip"
import { formatNumber } from "@/shared/helpers/format"

import { formatShare, plural } from "./format"
import {
  type CacheSplit,
  type CacheSplitStatus,
  lowestReuse,
  type PromptCacheCall,
  type PromptCacheData,
  type PromptCacheGroup,
} from "./promptCache"

const FROM_CACHE = "bg-chart-cat-1"
const NOT_FROM_CACHE = "bg-chart-cat-2"
const BAR_HEIGHT = "h-24"
const BAND = "flex flex-col gap-3 pt-5 pb-6"
// React Aria's unstyled Button: the design-system one carries an action's
// border and padding, which would leave a narrow bar no room for its fill.
const BAR_BUTTON =
  "flex flex-1 flex-col items-center gap-1 rounded-sm bg-transparent p-0 outline-none focus-visible:otari-focus-ring"

const LEGEND: { label: string; swatch: string }[] = [
  { label: "From cache", swatch: FROM_CACHE },
  { label: "Not from cache", swatch: NOT_FROM_CACHE },
]

function statusLabel(status: CacheSplitStatus): string {
  return status === "not-reported" ? "Not reported" : "Invalid token split"
}

function callDescription(call: PromptCacheCall): string {
  const model = call.model ? ` · ${call.model}` : ""
  if (!call.split) {
    return `Call ${call.callNumber}${model} · ${statusLabel(call.status)}`
  }
  const { input, cacheRead, uncached, readShare } = call.split
  return `Call ${call.callNumber}${model} · ${formatNumber(input)} input tokens · ${formatNumber(cacheRead)} from cache (${formatShare(readShare)}) · ${formatNumber(uncached)} not from cache`
}

function groupDescription(group: PromptCacheGroup): string {
  if (!group.totals) {
    return `${group.label}: no usable cache token breakdown`
  }
  return `${group.label}: ${formatNumber(group.totals.input)} input tokens, ${formatShare(group.totals.readShare)} read from cache, ${group.reported} of ${plural(group.total, "call")} reported a usable split`
}

function maxInputOf(splits: readonly (CacheSplit | null | undefined)[]) {
  return Math.max(0, ...splits.map((split) => split?.input ?? 0))
}

function StackedBar({
  split,
  heightPct,
}: {
  split?: CacheSplit | null
  heightPct: number
}) {
  if (!split) {
    return (
      <span className="flex h-full w-full items-end justify-center">
        <span
          aria-hidden="true"
          className="h-6 w-full border border-dashed border-border-strong bg-surface-subtle"
        />
      </span>
    )
  }
  return (
    <span className="flex h-full w-full items-end justify-center">
      <span
        aria-hidden="true"
        className="flex w-full flex-col-reverse overflow-hidden rounded-t-sm"
        style={{ height: `${Math.max(heightPct * 100, 3)}%` }}
      >
        {split.cacheRead > 0 ? (
          <span
            className={FROM_CACHE}
            style={{ flexGrow: split.cacheRead, flexBasis: 0 }}
          />
        ) : null}
        {split.uncached > 0 ? (
          <span
            className={NOT_FROM_CACHE}
            style={{ flexGrow: split.uncached, flexBasis: 0 }}
          />
        ) : null}
      </span>
    </span>
  )
}

function CallBars({
  calls,
  activeSpanId,
  onActivate,
  onSelect,
}: {
  calls: readonly PromptCacheCall[]
  activeSpanId: string | null
  onActivate: (spanId: string) => void
  onSelect: (spanId: string) => void
}) {
  const showNumbers = calls.length <= 20
  const maxInput = maxInputOf(calls.map((call) => call.split))
  return (
    <fieldset
      className={`m-0 min-w-0 border-0 p-0 ${showNumbers ? "" : "overflow-x-auto pb-1"}`}
      aria-label="Model calls"
    >
      <div
        className={`flex items-end gap-1 ${showNumbers ? "min-w-full" : "min-w-max"}`}
      >
        {calls.map((call) => (
          <Button
            key={call.spanId}
            aria-label={callDescription(call)}
            onHoverStart={() => onActivate(call.spanId)}
            onFocus={() => onActivate(call.spanId)}
            onPress={() => onSelect(call.spanId)}
            className={`${BAR_BUTTON} min-w-[1.125rem] ${
              activeSpanId === call.spanId ? "bg-surface-alt" : ""
            }`}
          >
            <span className={`flex ${BAR_HEIGHT} w-full items-end`}>
              <StackedBar
                split={call.split}
                heightPct={
                  call.split && maxInput > 0 ? call.split.input / maxInput : 1
                }
              />
            </span>
            {showNumbers ? (
              <span className="text-mono-caption text-subtle">
                {call.callNumber}
              </span>
            ) : null}
          </Button>
        ))}
      </div>
      {!showNumbers ? (
        <div
          aria-hidden="true"
          className="flex justify-between pt-1 text-mono-caption text-subtle"
        >
          <span>Call {calls[0]?.callNumber}</span>
          <span>Call {calls.at(-1)?.callNumber}</span>
        </div>
      ) : null}
    </fieldset>
  )
}

function GroupOverview({
  groups,
  openGroup,
  onToggle,
}: {
  groups: readonly PromptCacheGroup[]
  openGroup: number | null
  onToggle: (index: number) => void
}) {
  const maxInput = maxInputOf(groups.map((group) => group.totals))
  return (
    <fieldset
      className="m-0 flex min-w-0 items-end gap-1 overflow-x-auto border-0 p-0 pb-1"
      aria-label="Model call groups"
    >
      {groups.map((group) => {
        const isOpen = openGroup === group.index
        return (
          <Button
            key={group.index}
            aria-pressed={isOpen}
            aria-label={groupDescription(group)}
            onPress={() => onToggle(group.index)}
            className={`${BAR_BUTTON} min-w-[0.75rem] ${isOpen ? "bg-surface-alt" : ""}`}
          >
            <span className={`flex ${BAR_HEIGHT} w-full items-end`}>
              <StackedBar
                split={group.totals}
                heightPct={
                  group.totals && maxInput > 0
                    ? group.totals.input / maxInput
                    : 1
                }
              />
            </span>
            <span
              aria-hidden="true"
              className={`h-0.5 w-full rounded ${isOpen ? "bg-primary" : "bg-transparent"}`}
            />
          </Button>
        )
      })}
    </fieldset>
  )
}

function CallReadout({ call }: { call: PromptCacheCall | null }) {
  if (!call) return null
  return (
    <p
      className="text-caption text-subtle"
      data-testid="prompt-cache-call-readout"
    >
      {callDescription(call)}
    </p>
  )
}

function GroupReadout({ group }: { group: PromptCacheGroup }) {
  if (!group.totals || !group.lowest) {
    return (
      <div className="flex flex-col gap-1">
        <h5 className="text-emphasis">{group.label}</h5>
        <p className="text-caption text-subtle">
          {`No usable cache token breakdown. ${plural(group.total, "call")} loaded.`}
        </p>
      </div>
    )
  }
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h5 className="text-emphasis">{group.label}</h5>
        <p className="text-caption text-subtle">
          {`Total input ${formatNumber(group.totals.input)} tokens · ${formatShare(group.totals.readShare)} read from cache`}
        </p>
      </div>
      <p className="text-caption text-subtle">
        Lowest cache reuse: Call {group.lowest.callNumber} (
        {formatShare(group.lowest.readShare)})
      </p>
      <p className="text-caption text-subtle">
        {`${group.reported} of ${plural(group.total, "call")} reported a usable split`}
      </p>
    </div>
  )
}

export function PromptCache({
  data,
  openGroup,
  onOpenGroup,
  onSelect,
}: {
  data: PromptCacheData
  openGroup: number | null
  onOpenGroup: (index: number | null) => void
  onSelect: (spanId: string) => void
}) {
  const [activeSpanId, setActiveSpanId] = useState<string | null>(null)

  if (data.calls.length === 0) return null

  const { groups } = data
  const openedGroup =
    groups && openGroup !== null ? (groups[openGroup] ?? null) : null
  const visibleCalls = groups ? (openedGroup?.calls ?? []) : data.calls
  const activeCall =
    visibleCalls.find((call) => call.spanId === activeSpanId) ??
    lowestReuse(visibleCalls) ??
    visibleCalls[0] ??
    null

  const toggleGroup = (index: number) => {
    onOpenGroup(openGroup === index ? null : index)
    setActiveSpanId(null)
  }

  const calls = (
    <>
      <CallBars
        calls={visibleCalls}
        activeSpanId={activeCall?.spanId ?? null}
        onActivate={setActiveSpanId}
        onSelect={onSelect}
      />
      <CallReadout call={activeCall} />
    </>
  )

  return (
    <section aria-label="Prompt cache by model call" className={BAND}>
      <div className="flex flex-wrap items-center gap-2">
        <h4 className="text-title">Prompt cache by model call</h4>
        {data.truncated ? <Chip tone="neutral">Partial trace</Chip> : null}
      </div>

      {!data.hasUsableSplit ? (
        <p className="text-body text-muted">No usable cache token breakdown</p>
      ) : (
        <>
          <ul
            aria-label="Cache token legend"
            className="flex flex-wrap items-center gap-x-4 gap-y-1"
          >
            {LEGEND.map(({ label, swatch }) => (
              <li
                key={label}
                className="flex items-center gap-1.5 text-caption text-subtle"
              >
                <span
                  aria-hidden="true"
                  className={`size-2 shrink-0 ${swatch}`}
                />
                {label}
              </li>
            ))}
          </ul>

          {!groups ? (
            calls
          ) : (
            <>
              <GroupOverview
                groups={groups}
                openGroup={openGroup}
                onToggle={toggleGroup}
              />
              {openedGroup ? (
                <div className="flex flex-col gap-3 rounded-sm border border-border bg-surface-subtle p-3">
                  <GroupReadout group={openedGroup} />
                  {calls}
                </div>
              ) : (
                <p className="text-caption text-subtle">
                  Select a group to see its individual model calls.
                </p>
              )}
            </>
          )}
        </>
      )}
    </section>
  )
}
