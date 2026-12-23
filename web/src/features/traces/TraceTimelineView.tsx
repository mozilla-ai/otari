import {
  type ReactNode,
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react"
import { FiMaximize, FiMinus, FiPlus } from "react-icons/fi"

import { IconButton } from "@/design-system/actions/IconButton"
import { Chip } from "@/design-system/indicators/Chip"
import {
  Tooltip,
  type TooltipTriggerProps,
} from "@/design-system/overlays/Tooltip"
import { formatMoney } from "@/shared/helpers/format"

import { formatDuration } from "./format"
import { OBSERVATION_TYPES, type TypeKey, TypeMark } from "./observationTypes"
import { moveRowFocus } from "./rowFocus"
import { matchesSearch } from "./search"
import { pickTickStep } from "./timelineAxis"
import { buildTree, flattenTreeOrder, rolledUpCosts } from "./tree"
import type { Observation, ObservationTiming, Trace } from "./types"

// Structure after Langfuse's dense trace timeline (see LANGFUSE-LICENSE.md): a
// name gutter with connectors, a lane of bars on a shared time axis with
// gridlines, duration and cost on the bars, dashed idle bands.

const RAIL_WIDTH = 28
const GUTTER_MIN = 112
const GUTTER_MAX = 200
const GUTTER_FRACTION = 0.42
const LANE_MIN = 140
const INDENT = 14
const CONNECTOR_OFFSET = 6
const BAR_MAX_HEIGHT = 18
const LABEL_GAP = 6
const BAR_INSET = 4
const MIN_ZOOM = 1
const MAX_ZOOM = 32
const ZOOM_STEP = 1.6
const TICK_MIN_PX = 56
const IDLE_MIN_MS = 250
const IDLE_MIN_PX = 14
// Fira Code is monospace: 0.6em, so 11px text is 6.6px a glyph.
const MICRO_GLYPH_PX = 6.6
const LABEL_ITEM_GAP = 8

// Stretches of the trace where no leaf observation is running.
function idleGaps(
  observations: Trace["observations"],
  totalMs: number,
): { start: number; end: number }[] {
  const measured = observations.filter((o) => o.timing !== "unavailable")
  const parents = new Set(measured.map((o) => o.parentObservationId))
  const leaves = measured
    .filter((o) => !parents.has(o.id) && o.endMs > o.startMs)
    .sort((a, b) => a.startMs - b.startMs)
  const gaps: { start: number; end: number }[] = []
  let cursor = 0
  for (const leaf of leaves) {
    if (leaf.startMs - cursor >= IDLE_MIN_MS) {
      gaps.push({ start: cursor, end: leaf.startMs })
    }
    cursor = Math.max(cursor, leaf.endMs)
  }
  if (totalMs - cursor >= IDLE_MIN_MS)
    gaps.push({ start: cursor, end: totalMs })
  return gaps
}

function ZoomButton({
  label,
  isDisabled,
  onPress,
  children,
}: {
  label: string
  isDisabled?: boolean
  onPress: () => void
  children: ReactNode
}) {
  return (
    <Tooltip content={label}>
      <IconButton
        label={label}
        size="sm"
        isIconOnly
        isDisabled={isDisabled}
        onPress={onPress}
      >
        {children}
      </IconButton>
    </Tooltip>
  )
}

// A sub-second call on an hour's axis still draws wide enough to see and to pick.
const MIN_BAR_PX = 6

function barGeometry(
  timing: { startMs: number; endMs: number },
  totalMs: number,
  lanePx: number,
) {
  const duration = timing.endMs - timing.startMs
  const width = Math.max(MIN_BAR_PX, (duration / totalMs) * lanePx)
  return {
    left: Math.max(
      0,
      Math.min((timing.startMs / totalMs) * lanePx, lanePx - width),
    ),
    width,
    durationText: formatDuration(duration),
  }
}

const NO_LINES: boolean[] = []

// A row of its own, so picking a span re-renders the two rows whose highlight
// moves rather than every row of a long session.
function TimelineRow({
  id,
  type,
  name,
  depth,
  treeLines,
  isLast,
  timing,
  executor,
  cost,
  dimmed,
  selected,
  isTabStop,
  onSelect,
  totalMs,
  lanePx,
  gutter,
  hasNames,
  chip,
  chipLanePx = 0,
}: {
  chip?: Observation["chip"]
  chipLanePx?: number
  id: string | null
  type: TypeKey
  name: string
  executor?: string
  depth: number
  treeLines: boolean[]
  isLast: boolean
  timing: ObservationTiming
  cost: number
  dimmed: boolean
  selected: boolean
  isTabStop: boolean
  onSelect: (observationId: string | null) => void
  totalMs: number
  lanePx: number
  gutter: number
  hasNames: boolean
}) {
  const vocab = OBSERVATION_TYPES[type]
  const measured =
    timing.timing === "unavailable"
      ? undefined
      : barGeometry(timing, totalMs, lanePx)
  const durationText = measured?.durationText ?? "Timing unavailable"
  const left = measured?.left
  const width = measured?.width
  const costText = cost ? formatMoney(cost) : ""
  const labelPx =
    (durationText.length + costText.length) * MICRO_GLYPH_PX +
    (costText ? LABEL_ITEM_GAP : 0)
  const spaceAfter = measured
    ? lanePx - (measured.left + measured.width + LABEL_GAP)
    : 0
  const spaceBefore = measured ? measured.left - LABEL_GAP : 0
  const placement: "inside" | "after" | "before" | null = !measured
    ? null
    : labelPx + LABEL_ITEM_GAP <= measured.width
      ? "inside"
      : labelPx <= spaceAfter
        ? "after"
        : labelPx <= spaceBefore
          ? "before"
          : null
  const indent = depth * INDENT
  const isNative = executor === "provider"
  // The row itself is the tooltip's trigger, so an untimed row stays one
  // control rather than a button holding a second focusable one.
  const row = (trigger: TooltipTriggerProps = {}) => (
    <button
      {...trigger}
      type="button"
      data-trace-row
      tabIndex={isTabStop ? 0 : -1}
      aria-current={selected ? "true" : undefined}
      aria-label={`${vocab.label}, ${name}${isNative ? ", provider-run" : ""}${chip ? `, ${chip.label}` : ""}, ${durationText}`}
      onClick={(event) => {
        trigger.onClick?.(event)
        onSelect(id)
      }}
      onKeyDown={(event) => {
        trigger.onKeyDown?.(event)
        moveRowFocus(event)
      }}
      className={`otari-trace-ring group relative flex h-11 w-full cursor-pointer text-left md:h-[1.625rem] ${dimmed ? "opacity-30" : ""}`}
    >
      {selected ? (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 z-0 bg-primary-subtle"
        />
      ) : (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 z-0 hidden group-hover:block group-hover:bg-surface-alt"
        />
      )}
      <span
        style={{ width: gutter }}
        className="sticky left-0 z-10 shrink-0 overflow-hidden bg-surface"
      >
        {selected ? (
          <span
            aria-hidden="true"
            className="absolute inset-0 bg-primary-subtle"
          />
        ) : null}
        {hasNames ? (
          <>
            {treeLines.map((continues, a) =>
              a >= 1 && continues ? (
                <span
                  key={a}
                  aria-hidden="true"
                  style={{
                    left: (a - 1) * INDENT + CONNECTOR_OFFSET,
                  }}
                  className="absolute inset-y-0 w-px bg-border-strong"
                />
              ) : null,
            )}
            {depth >= 1 ? (
              <>
                <span
                  aria-hidden="true"
                  style={{
                    left: (depth - 1) * INDENT + CONNECTOR_OFFSET,
                    width: INDENT - CONNECTOR_OFFSET,
                  }}
                  className="absolute top-0 h-1/2 border-b border-l border-border-strong"
                />
                {!isLast ? (
                  <span
                    aria-hidden="true"
                    style={{
                      left: (depth - 1) * INDENT + CONNECTOR_OFFSET,
                    }}
                    className="absolute top-1/2 bottom-0 w-px bg-border-strong"
                  />
                ) : null}
              </>
            ) : null}
            <span
              style={{ paddingLeft: indent + 2 }}
              className="relative flex h-full items-center gap-1 pr-1"
            >
              <TypeMark type={type} className="size-3 shrink-0" />
              <span
                title={name}
                className="truncate text-shell-secondary text-foreground"
              >
                {name}
              </span>
            </span>
          </>
        ) : (
          <span className="grid h-full place-items-center">
            <TypeMark type={type} className="size-3" />
          </span>
        )}
      </span>
      <span className="relative block" style={{ width: lanePx }}>
        {!measured ? (
          <span className="flex h-full items-center px-2 text-caption">
            Timing unavailable
          </span>
        ) : (
          <span
            style={{
              left,
              width,
              height: `min(calc(100% - 1px), ${BAR_MAX_HEIGHT}px)`,
            }}
            className={`absolute top-1/2 -translate-y-1/2 ${vocab.barClass} ${selected ? "otari-trace-mark--selected" : ""}`}
          />
        )}
        {placement && measured ? (
          <span
            style={
              placement === "inside"
                ? {
                    left: measured.left + BAR_INSET,
                    maxWidth: measured.width - BAR_INSET,
                  }
                : placement === "after"
                  ? { left: measured.left + measured.width + LABEL_GAP }
                  : { right: lanePx - measured.left + LABEL_GAP }
            }
            className={`absolute top-1/2 z-[1] flex -translate-y-1/2 items-center gap-2 overflow-hidden text-mono-micro whitespace-nowrap ${placement === "inside" ? "text-trace-bar-ink" : "text-muted"}`}
          >
            <span>{durationText}</span>
            {costText ? <span>{costText}</span> : null}
          </span>
        ) : null}
      </span>
      {chipLanePx ? (
        <span
          style={{ width: chipLanePx }}
          className="sticky right-0 z-10 flex shrink-0 items-center bg-surface px-1.5"
        >
          {chip ? (
            <Chip tone={chip.tone} className="shrink-0 whitespace-nowrap">
              {chip.label}
            </Chip>
          ) : null}
        </span>
      ) : null}
    </button>
  )
  return (
    <li>
      {measured ? (
        row()
      ) : (
        <Tooltip
          content={
            isNative
              ? "The provider reported this tool call without execution timestamps."
              : "This span was recorded without timestamps."
          }
        >
          {(trigger) => row(trigger)}
        </Tooltip>
      )}
    </li>
  )
}

export function TraceTimelineView({
  trace,
  selectedId,
  onSelect,
  collapsed,
  query,
}: {
  trace: Trace
  selectedId: string | null
  onSelect: (observationId: string | null) => void
  collapsed: ReadonlySet<string>
  query: string
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const [viewWidth, setViewWidth] = useState(0)
  const [zoom, setZoom] = useState(1)
  const centerRatio = useRef<number | null>(null)

  const measure = useCallback((element: HTMLDivElement | null) => {
    scrollRef.current = element
    if (!element) return
    setViewWidth(element.clientWidth)
    const observer = new ResizeObserver(() => setViewWidth(element.clientWidth))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const roots = useMemo(() => buildTree(trace.observations), [trace])
  const items = useMemo(
    () => flattenTreeOrder(roots, collapsed),
    [roots, collapsed],
  )
  const costs = useMemo(() => rolledUpCosts(roots), [roots])
  const totalMs = Math.max(
    1,
    ...trace.observations.flatMap((o) =>
      o.timing === "unavailable" ? [] : [o.endMs],
    ),
  )

  // The gutter gives way to the icon rail when the lane would drop under its
  // minimum.
  const content = Math.max(viewWidth - 2, 0)
  const wanted = Math.min(
    Math.max(content * GUTTER_FRACTION, GUTTER_MIN),
    GUTTER_MAX,
  )
  const hasNames = content - wanted >= LANE_MIN
  const gutter = hasNames ? Math.round(wanted) : RAIL_WIDTH
  // Sized to the longest class a row names, so no chip is cut.
  const longestChip = Math.max(
    0,
    ...trace.observations.map((o) => o.chip?.label.length ?? 0),
  )
  const chipLanePx = longestChip ? Math.ceil(longestChip * 6.5) + 28 : 0
  const baseLane = Math.max(viewWidth - gutter - chipLanePx, 60)
  const lanePx = baseLane * zoom

  const gaps = useMemo(
    () => idleGaps(trace.observations, totalMs),
    [trace, totalMs],
  )
  const step = pickTickStep(totalMs, lanePx, TICK_MIN_PX)
  const ticks: number[] = []
  for (let t = 0; t <= totalMs; t += step) ticks.push(t)
  const x = (ms: number) => (ms / totalMs) * lanePx

  const zoomBy = (factor: number) => {
    const el = scrollRef.current
    if (el) {
      centerRatio.current =
        (el.scrollLeft + (el.clientWidth - gutter - chipLanePx) / 2) / lanePx
    }
    setZoom((z) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z * factor)))
  }

  // Keep what was in the middle of the view in the middle after a zoom.
  useLayoutEffect(() => {
    const el = scrollRef.current
    if (!el || centerRatio.current === null) return
    el.scrollLeft = Math.max(
      0,
      centerRatio.current * lanePx - (el.clientWidth - gutter - chipLanePx) / 2,
    )
    centerRatio.current = null
  }, [lanePx, gutter, chipLanePx])

  // The idle stretches wide enough to hold their own label. The labels take a
  // line of their own under the ticks, which would otherwise run through them.
  const idleLabels = gaps
    .map((gap) => ({
      gap,
      text: `${formatDuration(gap.end - gap.start)} idle`,
    }))
    .filter(
      ({ gap, text }) =>
        x(gap.end) - x(gap.start) >= text.length * MICRO_GLYPH_PX + LABEL_GAP,
    )
  const hasIdleLine = idleLabels.length > 0

  const fitted = zoom === MIN_ZOOM
  const hasQuery = query.trim().length > 0
  // The open row takes Tab; one hidden under a collapsed parent hands it to the
  // session row.
  const tabStop = items.some(({ node }) => node.obs.id === selectedId)
    ? selectedId
    : null

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="otari-toolbar flex h-11 shrink-0 items-center gap-1 border-b border-border-subtle px-2">
        <ZoomButton
          label="Zoom out"
          isDisabled={fitted}
          onPress={() => zoomBy(1 / ZOOM_STEP)}
        >
          <FiMinus aria-hidden="true" className="size-3.5" />
        </ZoomButton>
        <ZoomButton
          label="Zoom in"
          isDisabled={zoom >= MAX_ZOOM}
          onPress={() => zoomBy(ZOOM_STEP)}
        >
          <FiPlus aria-hidden="true" className="size-3.5" />
        </ZoomButton>
        <ZoomButton
          label={fitted ? "Whole trace already fits" : "Fit whole trace"}
          isDisabled={fitted}
          onPress={() => {
            setZoom(MIN_ZOOM)
            if (scrollRef.current) scrollRef.current.scrollLeft = 0
          }}
        >
          <FiMaximize aria-hidden="true" className="size-3.5" />
        </ZoomButton>
      </div>

      <div
        ref={measure}
        className="min-h-0 flex-1 overflow-auto overscroll-x-contain"
      >
        <div
          style={{ width: gutter + lanePx + chipLanePx }}
          className="relative min-h-full"
        >
          <div
            className={`sticky top-0 z-20 flex border-b border-border-subtle bg-surface ${hasIdleLine ? "h-9" : "h-[1.125rem]"}`}
          >
            <div
              style={{ width: gutter }}
              className="sticky left-0 z-10 shrink-0 bg-surface"
            />
            <div className="relative" style={{ width: lanePx }}>
              {ticks.map((t) => (
                <span
                  key={t}
                  style={{ left: x(t) }}
                  className="absolute inset-y-0 border-l border-border-strong"
                >
                  <span className="absolute top-0 left-1 text-mono-micro leading-[1.125rem] whitespace-nowrap text-subtle">
                    {formatDuration(t)}
                  </span>
                </span>
              ))}
              {idleLabels.map(({ gap, text }) => (
                <span
                  key={`g${gap.start}`}
                  style={{
                    left: x(gap.start),
                    width: x(gap.end) - x(gap.start),
                  }}
                  className="absolute bottom-0 truncate bg-surface text-center text-mono-micro leading-[1.125rem] text-subtle"
                >
                  {text}
                </span>
              ))}
            </div>
          </div>

          <div
            aria-hidden="true"
            style={{ left: gutter, width: lanePx }}
            className={`pointer-events-none absolute bottom-0 ${hasIdleLine ? "top-9" : "top-[1.125rem]"}`}
          >
            {ticks.map((t) => (
              <span
                key={t}
                style={{ left: x(t) }}
                className="pointer-events-none absolute inset-y-0 border-l border-border"
              />
            ))}
            {gaps
              .filter((gap) => x(gap.end) - x(gap.start) >= IDLE_MIN_PX)
              .map((gap) => (
                <span
                  key={gap.start}
                  style={{
                    left: x(gap.start),
                    width: Math.max(2, x(gap.end) - x(gap.start)),
                  }}
                  className="absolute inset-y-0 border-x border-dashed border-border-strong"
                />
              ))}
          </div>

          <ul
            aria-label="Timeline"
            data-trace-rows
            className="relative flex flex-col"
          >
            <TimelineRow
              id={null}
              type="TRACE"
              name={trace.name}
              depth={0}
              treeLines={NO_LINES}
              isLast
              timing={{ startMs: 0, endMs: totalMs }}
              cost={trace.gateway?.cost ?? 0}
              dimmed={false}
              selected={selectedId === null}
              isTabStop={tabStop === null}
              onSelect={onSelect}
              totalMs={totalMs}
              lanePx={lanePx}
              gutter={gutter}
              hasNames={hasNames}
            />
            {items.map(({ node, treeLines, isLast }) => (
              <TimelineRow
                key={node.obs.id}
                id={node.obs.id}
                type={node.obs.type}
                name={node.obs.name}
                depth={node.depth}
                treeLines={treeLines}
                isLast={isLast}
                timing={node.obs}
                executor={node.obs.executor}
                chip={node.obs.chip}
                chipLanePx={chipLanePx}
                cost={costs.get(node.obs.id) ?? 0}
                dimmed={hasQuery && !matchesSearch(node.obs, query)}
                selected={selectedId === node.obs.id}
                isTabStop={tabStop === node.obs.id}
                onSelect={onSelect}
                totalMs={totalMs}
                lanePx={lanePx}
                gutter={gutter}
                hasNames={hasNames}
              />
            ))}
          </ul>
        </div>
      </div>
    </div>
  )
}
