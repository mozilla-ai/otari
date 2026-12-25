import {
  type ComponentProps,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react"
import { Button } from "react-aria-components"

import { Chip } from "@/design-system/indicators/Chip"
import { formatNumber } from "@/shared/helpers/format"

import { Head } from "./BandHead"
import { formatShare, plural } from "./format"
import {
  type CacheSplit,
  type CacheSplitStatus,
  labeledCalls,
  type PromptCacheCall,
  type PromptCacheData,
} from "./promptCache"

const FROM_CACHE = "bg-chart-cat-1"
const NOT_FROM_CACHE = "bg-chart-cat-2"
const NO_DATA = "border border-dashed border-border-strong bg-surface-subtle"
const BAR_HEIGHT = "h-24"
const BAR_MIN_WIDTH = 18
const BAR_GAP = 4
const BAND = "otari-gutter flex flex-col gap-3 pt-5 pb-6"
const BAR_BUTTON =
  "flex min-w-[1.125rem] flex-1 flex-col items-center gap-1 rounded-sm bg-transparent p-0 outline-none focus-visible:otari-focus-ring"
const TEXT_BUTTON =
  "rounded-sm text-link underline outline-none hover:text-link-hover focus-visible:otari-focus-ring"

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

function modelsCalled(calls: PromptCacheCall[]): string {
  const models = new Set(
    calls.flatMap((call) => (call.model ? [call.model] : [])),
  )
  if (models.size === 0) return ""
  if (models.size === 1) return ` to ${[...models][0]}`
  return ` to ${models.size} models`
}

function StackedBar({
  split,
  heightPct,
}: {
  split?: CacheSplit
  heightPct: number
}) {
  if (!split) {
    return <span aria-hidden="true" className={`h-6 w-full ${NO_DATA}`} />
  }
  return (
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
  )
}

function LowestReuse({
  call,
  onJump,
}: {
  call: PromptCacheCall | null
  onJump: (call: PromptCacheCall) => void
}) {
  if (!call?.split) return null
  return (
    <p className="text-caption text-subtle">
      Lowest cache reuse:{" "}
      <Button className={TEXT_BUTTON} onPress={() => onJump(call)}>
        {`Call ${call.callNumber} (${formatShare(call.split.readShare)})`}
      </Button>
    </p>
  )
}

type BarKeyEvent = Parameters<
  NonNullable<ComponentProps<typeof Button>["onKeyDown"]>
>[0]

interface BarHandlers {
  hover: (spanId: string | null) => void
  focus: (spanId: string) => void
  key: (event: BarKeyEvent, index: number) => void
  press: (spanId: string) => void
}

// A session can load thousands of calls, so `handlers` must keep a stable identity.
const Bar = memo(function Bar({
  call,
  index,
  heightPct,
  isChosen,
  label,
  handlers,
}: {
  call: PromptCacheCall
  index: number
  heightPct: number
  isChosen: boolean
  label: number | null
  handlers: BarHandlers
}) {
  return (
    <Button
      data-span-id={call.spanId}
      aria-label={callDescription(call)}
      excludeFromTabOrder={!isChosen}
      onHoverStart={() => handlers.hover(call.spanId)}
      onHoverEnd={() => handlers.hover(null)}
      onFocus={() => handlers.focus(call.spanId)}
      onKeyDown={(event) => handlers.key(event, index)}
      onPress={() => handlers.press(call.spanId)}
      className={BAR_BUTTON}
    >
      <span className={`flex ${BAR_HEIGHT} w-full items-end justify-center`}>
        <StackedBar split={call.split} heightPct={heightPct} />
      </span>
      <span
        aria-hidden="true"
        className={`h-5 whitespace-nowrap text-mono-caption ${isChosen ? "border-current border-b-2 font-semibold" : "text-subtle"}`}
      >
        {label ?? ""}
      </span>
    </Button>
  )
})

export function PromptCache({
  data,
  callId,
  onCallChange,
  onSelect,
  isReturning = false,
}: {
  data: PromptCacheData
  /** The call last opened from the chart, which the strip returns to; null for the outlier, or else the first call. */
  callId: string | null
  onCallChange: (spanId: string) => void
  onSelect: (spanId: string) => void
  /** Mounted by "Back to the session", so focus lands on the remembered call. */
  isReturning?: boolean
}) {
  const [focusedId, setFocusedId] = useState<string | null>(null)
  const [hoveredId, setHoveredId] = useState<string | null>(null)
  const [width, setWidth] = useState(0)
  const strip = useRef<HTMLFieldSetElement | null>(null)
  const measure = useCallback((element: HTMLFieldSetElement | null) => {
    strip.current = element
    if (!element) return
    setWidth(element.clientWidth)
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(entry.contentRect.width)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const { calls } = data
  const byId = useMemo(
    () => new Map(calls.map((call) => [call.spanId, call])),
    [calls],
  )
  const focused = focusedId ? byId.get(focusedId) : undefined
  const chosen =
    focused ??
    (callId ? byId.get(callId) : undefined) ??
    data.outlier ??
    calls[0] ??
    null
  const chosenId = chosen?.spanId ?? null

  // scrollIntoView would scroll the panel too.
  const revealBar = useCallback((spanId: string) => {
    const element = strip.current
    const bar = element?.querySelector<HTMLElement>(
      `[data-span-id="${CSS.escape(spanId)}"]`,
    )
    if (!element || !bar) return null
    const left = bar.offsetLeft
    const right = left + bar.offsetWidth
    if (
      left < element.scrollLeft ||
      right > element.scrollLeft + element.clientWidth
    ) {
      element.scrollLeft = left - (element.clientWidth - bar.offsetWidth) / 2
    }
    return bar
  }, [])

  // React Aria cancels a press whose bar moves from under the pointer, so
  // focus alone must not scroll the strip.
  const hasFocused = focused !== undefined
  // A strip mounted in a hidden pane measures 0 wide and cannot scroll yet.
  const isVisible = width > 0
  useEffect(() => {
    if (chosenId && !hasFocused && isVisible) revealBar(chosenId)
  }, [chosenId, hasFocused, isVisible, revealBar])

  const focusCall = (call: PromptCacheCall) => {
    setFocusedId(call.spanId)
    revealBar(call.spanId)?.focus({ preventScroll: true })
  }
  const shouldFocus = useRef(isReturning)
  useEffect(() => {
    if (!shouldFocus.current || !chosenId) return
    shouldFocus.current = false
    strip.current
      ?.querySelector<HTMLElement>(`[data-span-id="${CSS.escape(chosenId)}"]`)
      ?.focus({ preventScroll: true })
  }, [chosenId])
  const latest = useRef({ calls, focusCall, onCallChange, onSelect })
  latest.current = { calls, focusCall, onCallChange, onSelect }
  const handlers = useMemo<BarHandlers>(
    () => ({
      hover: setHoveredId,
      focus: setFocusedId,
      key: (event, index) => {
        const { calls: all, focusCall: go } = latest.current
        const target =
          event.key === "ArrowRight"
            ? all[index + 1]
            : event.key === "ArrowLeft"
              ? all[index - 1]
              : event.key === "Home"
                ? all[0]
                : event.key === "End"
                  ? all.at(-1)
                  : undefined
        if (!target) {
          // React Aria stops propagation by default, and the panel listens on document.
          event.continuePropagation()
          return
        }
        event.preventDefault()
        go(target)
      },
      press: (spanId) => {
        latest.current.onCallChange(spanId)
        latest.current.onSelect(spanId)
      },
    }),
    [],
  )

  const maxInput = useMemo(
    () => Math.max(0, ...calls.map((call) => call.split?.input ?? 0)),
    [calls],
  )
  const barWidth = Math.max(
    BAR_MIN_WIDTH,
    (width - BAR_GAP * (calls.length - 1)) / calls.length,
  )
  const chosenNumber = chosen?.callNumber
  const outlierNumber = data.outlier?.callNumber
  const labels = useMemo(
    () =>
      labeledCalls(
        calls.map((call) => call.callNumber),
        {
          barWidth,
          marked: [chosenNumber, outlierNumber].filter(
            (n): n is number => n !== undefined,
          ),
        },
      ),
    [calls, barWidth, chosenNumber, outlierNumber],
  )

  if (calls.length === 0) return null

  const shown = (hoveredId ? byId.get(hoveredId) : undefined) ?? chosen

  return (
    <section aria-label="Prompt cache" className={BAND}>
      <Head
        verb="Prompt cache"
        counts={[`${plural(calls.length, "call")}${modelsCalled(calls)}`]}
      />
      {data.truncated ? <Chip tone="neutral">Partial trace</Chip> : null}

      {!data.hasUsableSplit ? (
        <p className="text-body text-muted">No usable cache token breakdown</p>
      ) : (
        <>
          <LowestReuse call={data.outlier} onJump={focusCall} />
          <ul
            aria-label="Cache token legend"
            className="flex flex-wrap items-center gap-x-4 gap-y-1"
          >
            {[
              ...LEGEND,
              ...(calls.some((call) => !call.split)
                ? [
                    {
                      label: "No cache data (failed or not reported)",
                      swatch: NO_DATA,
                    },
                  ]
                : []),
            ].map(({ label, swatch }) => (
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
          <fieldset
            ref={measure}
            aria-label="Model calls"
            className="relative m-0 min-w-0 overflow-x-auto border-0 p-0 pb-1"
          >
            <div className="flex w-max min-w-full items-end gap-1">
              {calls.map((call, index) => (
                <Bar
                  key={call.spanId}
                  call={call}
                  index={index}
                  heightPct={
                    call.split && maxInput > 0 ? call.split.input / maxInput : 1
                  }
                  isChosen={call.spanId === chosenId}
                  label={labels.has(call.callNumber) ? call.callNumber : null}
                  handlers={handlers}
                />
              ))}
            </div>
          </fieldset>
          {shown ? (
            <p
              className="text-caption text-subtle"
              data-testid="prompt-cache-call-readout"
            >
              {callDescription(shown)}
            </p>
          ) : null}
        </>
      )}
    </section>
  )
}
