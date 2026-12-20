import { useMemo, useState } from "react"

import type { TraceSpan } from "@/client"
import { Chip } from "@/design-system/indicators/Chip"
import { formatNumber } from "@/shared/helpers/format"

import { formatShare, plural } from "./format"
import {
  buildPromptCache,
  type CacheSplit,
  type CacheSplitStatus,
  type PromptCacheCall,
  type PromptCacheGroup,
} from "./promptCache"

const FRESH = "bg-chart-cat-1"
const CACHE_READ = "bg-chart-ramp-3"
const CACHE_WRITE = "bg-chart-ramp-4"
const BAR_HEIGHT = "h-24"
const BAND = "flex flex-col gap-3 pt-5 pb-6"

const LEGEND: { label: string; swatch: string }[] = [
  { label: "Fresh input", swatch: FRESH },
  { label: "Cache read", swatch: CACHE_READ },
  { label: "Cache write", swatch: CACHE_WRITE },
]

function statusLabel(status: CacheSplitStatus): string {
  return status === "not-reported" ? "Not reported" : "Invalid token split"
}

function callDescription(call: PromptCacheCall): string {
  const model = call.model ? ` · ${call.model}` : ""
  if (!call.split) {
    return `Call ${call.callNumber}${model} · ${statusLabel(call.status)}`
  }
  const { input, fresh, cacheRead, cacheWrite, readShare } = call.split
  return `Call ${call.callNumber}${model} · ${formatNumber(input)} input tokens · ${formatNumber(fresh)} fresh input · ${formatNumber(cacheRead)} cache read (${formatShare(readShare)}) · ${formatNumber(cacheWrite)} cache write`
}

function groupDescription(group: PromptCacheGroup): string {
  if (!group.totals || !group.lowest) {
    return `${group.label}: no usable cache token breakdown`
  }
  return `${group.label}: ${formatNumber(group.totals.input)} input tokens, ${formatShare(group.totals.readShare)} read from cache, ${group.reported} of ${plural(group.total, "call")} reported a usable split`
}

function StackedBar({
  split,
  heightPct,
}: {
  split?: CacheSplit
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
        {split.fresh > 0 ? (
          <span
            className={FRESH}
            style={{ flexGrow: split.fresh, flexBasis: 0 }}
          />
        ) : null}
        {split.cacheRead > 0 ? (
          <span
            className={CACHE_READ}
            style={{ flexGrow: split.cacheRead, flexBasis: 0 }}
          />
        ) : null}
        {split.cacheWrite > 0 ? (
          <span
            className={CACHE_WRITE}
            style={{ flexGrow: split.cacheWrite, flexBasis: 0 }}
          />
        ) : null}
      </span>
    </span>
  )
}

function CallBars({
  calls,
  maxInput,
  activeCallNumber,
  onActivate,
  onSelect,
}: {
  calls: readonly PromptCacheCall[]
  maxInput: number
  activeCallNumber: number | null
  onActivate: (callNumber: number) => void
  onSelect: (spanId: string) => void
}) {
  const showNumbers = calls.length <= 20
  const active = activeCallNumber ?? calls[0]?.callNumber ?? null
  return (
    <div className="flex flex-col gap-1">
      <fieldset
        className={`m-0 min-w-0 border-0 p-0 ${showNumbers ? "" : "overflow-x-auto pb-1"}`}
        aria-label="Model calls"
      >
        <div
          className={
            showNumbers
              ? "flex min-w-full items-end gap-1"
              : "flex min-w-max items-end gap-1"
          }
        >
          {calls.map((call) => {
            const heightPct =
              call.split && maxInput > 0 ? call.split.input / maxInput : 1
            return (
              <button
                key={call.spanId}
                type="button"
                aria-label={callDescription(call)}
                title={callDescription(call)}
                onMouseEnter={() => onActivate(call.callNumber)}
                onFocus={() => onActivate(call.callNumber)}
                onClick={() => {
                  onActivate(call.callNumber)
                  onSelect(call.spanId)
                }}
                className={`group flex min-w-[1.125rem] flex-1 flex-col items-center gap-1 rounded-sm bg-transparent p-0 outline-none focus-visible:otari-focus-ring ${
                  active === call.callNumber ? "bg-surface-alt" : ""
                }`}
              >
                <span
                  className={`flex ${BAR_HEIGHT} w-full items-end justify-center rounded-t-sm`}
                >
                  <StackedBar split={call.split} heightPct={heightPct} />
                </span>
                {showNumbers ? (
                  <span className="text-mono-caption text-subtle">
                    {call.callNumber}
                  </span>
                ) : null}
              </button>
            )
          })}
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
    </div>
  )
}

function GroupOverview({
  groups,
  maxInput,
  selectedIndex,
  onSelect,
}: {
  groups: readonly PromptCacheGroup[]
  maxInput: number
  selectedIndex: number | null
  onSelect: (index: number) => void
}) {
  return (
    <div className="overflow-x-auto pb-1">
      <fieldset
        className="m-0 flex min-w-full items-end gap-1 border-0 p-0"
        aria-label="Model call groups"
      >
        {groups.map((group) => {
          const heightPct =
            group.totals && maxInput > 0 ? group.totals.input / maxInput : 1
          const selected = selectedIndex === group.index
          return (
            <button
              key={group.index}
              type="button"
              aria-pressed={selected}
              aria-label={groupDescription(group)}
              title={groupDescription(group)}
              onClick={() => onSelect(group.index)}
              className={`flex min-w-[0.75rem] flex-1 flex-col items-center gap-1 rounded-sm bg-transparent p-0 outline-none focus-visible:otari-focus-ring ${
                selected ? "bg-surface-alt" : ""
              }`}
            >
              <span
                className={`flex ${BAR_HEIGHT} w-full items-end justify-center rounded-t-sm`}
              >
                <StackedBar
                  split={group.totals ?? undefined}
                  heightPct={heightPct}
                />
              </span>
              <span
                aria-hidden="true"
                className={`h-0.5 w-full rounded ${selected ? "bg-primary" : "bg-transparent"}`}
              />
            </button>
          )
        })}
      </fieldset>
    </div>
  )
}

function CallReadout({ call }: { call: PromptCacheCall | null }) {
  if (!call) return null
  return (
    <p
      aria-live="polite"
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
  spans,
  truncated = false,
  onSelect,
}: {
  spans?: readonly TraceSpan[]
  truncated?: boolean
  onSelect?: (spanId: string) => void
}) {
  const data = useMemo(
    () => buildPromptCache(spans ?? [], { truncated }),
    [spans, truncated],
  )
  const [selectedGroupIndex, setSelectedGroupIndex] = useState<number | null>(
    null,
  )
  const [activeCallNumber, setActiveCallNumber] = useState<number | null>(null)
  const [previous, setPrevious] = useState({ spans, truncated })
  if (previous.spans !== spans || previous.truncated !== truncated) {
    setPrevious({ spans, truncated })
    setSelectedGroupIndex(null)
    setActiveCallNumber(null)
  }

  if (data.calls.length === 0) return null

  const groups = data.groups
  const selectedGroup =
    groups && selectedGroupIndex !== null
      ? (groups[selectedGroupIndex] ?? null)
      : null
  const visibleCalls = groups ? (selectedGroup?.calls ?? []) : data.calls
  const maxInput = groups
    ? Math.max(0, ...groups.map((group) => group.totals?.input ?? 0))
    : Math.max(0, ...visibleCalls.map((call) => call.split?.input ?? 0))
  const activeCall =
    visibleCalls.find((call) => call.callNumber === activeCallNumber) ??
    visibleCalls[0] ??
    null

  const selectGroup = (index: number) => {
    setSelectedGroupIndex(index)
    setActiveCallNumber(null)
  }

  return (
    <section aria-label="Prompt cache by model call" className={BAND}>
      <div className="flex flex-wrap items-center gap-2">
        <h4 className="text-title">Prompt cache by model call</h4>
        {truncated ? <Chip tone="neutral">Partial trace</Chip> : null}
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

          {groups ? (
            <>
              <GroupOverview
                groups={groups}
                maxInput={maxInput}
                selectedIndex={selectedGroupIndex}
                onSelect={selectGroup}
              />
              {selectedGroup ? (
                <div className="flex flex-col gap-3 rounded-sm border border-border bg-surface-subtle p-3">
                  <GroupReadout group={selectedGroup} />
                  <CallBars
                    calls={selectedGroup.calls}
                    maxInput={Math.max(
                      0,
                      ...selectedGroup.calls.map(
                        (call) => call.split?.input ?? 0,
                      ),
                    )}
                    activeCallNumber={activeCallNumber}
                    onActivate={setActiveCallNumber}
                    onSelect={(spanId) => onSelect?.(spanId)}
                  />
                  <CallReadout call={activeCall} />
                </div>
              ) : (
                <p className="text-caption text-subtle">
                  Select a group to see its individual model calls.
                </p>
              )}
            </>
          ) : (
            <>
              <CallBars
                calls={data.calls}
                maxInput={maxInput}
                activeCallNumber={activeCallNumber}
                onActivate={setActiveCallNumber}
                onSelect={(spanId) => onSelect?.(spanId)}
              />
              <CallReadout call={activeCall} />
            </>
          )}
        </>
      )}
    </section>
  )
}
