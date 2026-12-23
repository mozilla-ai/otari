import { type ReactNode, useEffect, useMemo, useRef, useState } from "react"
import { FiChevronLeft } from "react-icons/fi"

import { Button } from "@/design-system/actions/Button"
import { CopyableValue } from "@/design-system/actions/CopyField"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Segmented } from "@/design-system/navigation/Segmented"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { Tooltip } from "@/design-system/overlays/Tooltip"

import { HarnessMark } from "@/shared/components/marks/BrandMark"
import { PeekPanel, ResizeHandle } from "@/shared/components/PeekPanel"
import { hasHarnessMark, hasLanguageMark } from "@/shared/helpers/brandMarkKeys"
import { formatMoney, formatNumber, formatPct } from "@/shared/helpers/format"
import { agentContext } from "./agentPrompt"
import { CostCard } from "./CostCard"
import { ExplainCard } from "./ExplainCard"
import type { NoInput } from "./explain"
import {
  formatDuration,
  formatRelativeTime,
  formatTraceTimestamp,
} from "./format"
import { GateCard, VERDICT } from "./GateCard"
import { GatesView, stoppedBy } from "./GatesView"
import { GatewayCall } from "./GatewayCall"
import { GatewayPanel } from "./GatewayPanel"
import { type Format, hasFormattedForm, IOBlock } from "./IOBlock"
import { LogView } from "./LogView"
import { NavHeader, type NavView } from "./NavHeader"
import { NoInputNote } from "./NoInputNote"
import { OBSERVATION_TYPES, type TypeKey, TypeMark } from "./observationTypes"
import { readRememberedNavView, rememberNavView } from "./rememberedTraceView"
import { SearchChargeCard, SearchChargeLinesCard } from "./SearchChargeCard"
import type { SessionStats } from "./sessionStats"
import { TraceTimelineView } from "./TraceTimelineView"
import { TraceTreeView } from "./TraceTreeView"
import { type Observation, summarizeTrace, type Trace } from "./types"

type PeekTab = "preview" | "attributes" | "log" | "gates"

// Attributes belong to a span, so that tab shows only while one is selected.
const ALL_TABS: { id: PeekTab; label: string }[] = [
  { id: "preview", label: "Preview" },
  { id: "attributes", label: "Attributes" },
  { id: "log", label: "Log view" },
  { id: "gates", label: "Gates" },
]

const FORMAT_OPTIONS = [
  { value: "formatted", label: "Formatted" },
  { value: "raw", label: "Raw" },
]

// The tree pane's share of the body, between these bounds, and one arrow
// press on its divider.
const NAV_DEFAULT_FRACTION = 0.4
const NAV_MIN_FRACTION = 0.2
const NAV_MAX_FRACTION = 0.7
const NAV_STEP = 0.04
// Whatever the share, the tree keeps NAV_MIN and the span beside it keeps
// DETAIL_MIN (`md:min-w-[22.5rem]` below); collapsed, the tree is its toggle.
const NAV_MIN = "17.5rem"
const DETAIL_MIN = "22.5rem"
const NAV_COLLAPSED = "2.5rem"

function Breakdown({ rows }: { rows: [string, string | undefined][] }) {
  return (
    <dl className="grid grid-cols-[auto_auto] gap-x-4 gap-y-0.5 text-mono-caption">
      {rows
        .filter(([, value]) => value)
        .map(([key, value]) => (
          <div key={key} className="contents">
            <dt>{key}</dt>
            <dd className="text-right">{value}</dd>
          </div>
        ))}
    </dl>
  )
}

const DOTTED =
  "underline decoration-dotted decoration-control-border underline-offset-4"

// The figures only the spans can give a session's line, each as wide as it
// usually reads ("4 models", "12 tool calls"), so the line wraps where it will
// once they land rather than growing a row under the tabs.
const PENDING_FIGURE_WIDTHS = ["w-[8ch]", "w-[12ch]"]

const STATUS_TITLE: Record<Observation["level"], string> = {
  ERROR: "Error",
  WARNING: "Warning",
  DEFAULT: "Status",
}

const STATUS_TONE: Record<Observation["level"], string> = {
  ERROR: "bg-danger-subtle text-danger",
  WARNING: "bg-warning-subtle text-warning",
  DEFAULT: "bg-surface-alt text-muted",
}

function PreviewBody({
  input,
  output,
  noInput,
  statusMessage,
  level,
  format,
}: {
  input: unknown
  output: unknown
  noInput?: NoInput
  statusMessage?: string
  level: Observation["level"]
  format: Format
}) {
  const empty = input == null && output == null
  if (empty && !statusMessage && !noInput) return null
  return (
    <>
      {statusMessage ? (
        <section className="flex flex-col gap-1.5">
          <h3 className="text-overline">{STATUS_TITLE[level]}</h3>
          <p
            className={`px-3 py-2 whitespace-pre-wrap break-words ${STATUS_TONE[level]}`}
          >
            {statusMessage}
          </p>
        </section>
      ) : null}
      {input == null && noInput ? (
        <NoInputNote noInput={noInput} className="text-subtle" />
      ) : null}
      <IOBlock label="Input" value={input} format={format} />
      <IOBlock label="Output" value={output} format={format} />
    </>
  )
}

function Attributes({
  trace,
  observation,
}: {
  trace: Trace
  observation: Observation
}) {
  const rows: [string, string | undefined][] = [
    ["Type", OBSERVATION_TYPES[observation.type].label],
    // The usual level says nothing, as in the tree, where only the others earn a chip.
    [
      "Level",
      observation.level === "DEFAULT"
        ? undefined
        : STATUS_TITLE[observation.level],
    ],
    ["Status message", observation.statusMessage],
    ["Model", observation.model],
    ["Provider", observation.provider],
    [
      "Input tokens",
      observation.promptTokens != null
        ? formatNumber(observation.promptTokens) +
          (observation.cachedTokens
            ? ` (${formatNumber(observation.cachedTokens)} cached)`
            : "")
        : undefined,
    ],
    [
      "Cache write tokens",
      observation.cacheWriteTokens
        ? formatNumber(observation.cacheWriteTokens)
        : undefined,
    ],
    [
      "Output tokens",
      observation.completionTokens != null
        ? formatNumber(observation.completionTokens)
        : undefined,
    ],
    [
      "Reasoning tokens",
      observation.reasoningTokens
        ? formatNumber(observation.reasoningTokens)
        : undefined,
    ],
    [
      "Total cost",
      observation.cost != null ? formatMoney(observation.cost) : undefined,
    ],
    [
      "Start",
      observation.timing === "unavailable"
        ? undefined
        : formatRelativeTime(observation.startMs, true),
    ],
    [
      "Duration",
      observation.timing === "unavailable"
        ? "Timing unavailable"
        : formatDuration(observation.endMs - observation.startMs),
    ],
    ["ID", observation.id],
    ["Trace ID", trace.id],
    ...Object.entries(observation.metadata ?? {}),
  ]
  return (
    // Keys and values wrap anywhere: a dotted attribute key or an ID has no
    // space to break at, and would otherwise run into the next column.
    <dl className="grid grid-cols-[fit-content(16rem)_minmax(0,1fr)] gap-x-4 gap-y-2">
      {rows
        .filter(([, value]) => value)
        .map(([key, value]) => (
          <div key={key} className="contents">
            <dt className="wrap-anywhere text-muted">{key}</dt>
            <dd className="wrap-anywhere text-body">{value}</dd>
          </div>
        ))}
    </dl>
  )
}

/**
 * What a session's header draws: the mark the Sessions list gives it (its
 * agent's, else its client's language), and otherwise the trace glyph.
 */
function ClientIcon({ trace, type }: { trace: Trace; type: TypeKey }) {
  const { harness, clientLanguage } = trace
  if (
    (harness && hasHarnessMark(harness)) ||
    (clientLanguage && hasLanguageMark(clientLanguage))
  ) {
    return <HarnessMark harness={harness ?? null} language={clientLanguage} />
  }
  return <TypeMark type={type} className="size-5" />
}

// The session's tool calls and gate runs, each with its breakdown on hover.
function SessionCounts({ stats }: { stats: SessionStats }) {
  const calls = stats.toolCalls
  const runs = stats.gates.runs
  return (
    <>
      {calls > 0 ? (
        <Tooltip
          content={
            <Breakdown
              rows={[
                ...stats.tools.map((tally): [string, string] => [
                  tally.tool,
                  formatNumber(tally.calls),
                ]),
                ...(stats.inSubagents > 0
                  ? [
                      ["In subagents", formatNumber(stats.inSubagents)] as [
                        string,
                        string,
                      ],
                    ]
                  : []),
              ]}
            />
          }
        >
          {(props) => (
            <button type="button" {...props} className={DOTTED}>
              {formatNumber(calls)} tool call{calls === 1 ? "" : "s"}
            </button>
          )}
        </Tooltip>
      ) : null}
      {runs > 0 ? (
        <Tooltip
          content={
            <Breakdown
              rows={Object.entries(stats.gates.verdicts).map(
                ([verdict, count]): [string, string] => [
                  VERDICT[verdict as keyof typeof VERDICT].word,
                  formatNumber(count),
                ],
              )}
            />
          }
        >
          {(props) => (
            <button type="button" {...props} className={DOTTED}>
              {formatNumber(runs)} gate{runs === 1 ? "" : "s"} run
            </button>
          )}
        </Tooltip>
      ) : null}
    </>
  )
}

export function TracePeek({
  trace,
  error,
  initialSpanId = "",
  onSpanChange,
  onClose,
  onPrevious,
  onNext,
  notice,
  actions,
}: {
  trace: Trace
  /** Why the session's spans could not be read, when they could not. */
  error?: unknown
  /** The span to open on, as a link names it. Read once, when the panel opens. */
  initialSpanId?: string
  /** Reports each span picked in the panel ("" for the session), so the URL can follow it. */
  onSpanChange?: (spanId: string) => void
  onClose: () => void
  onPrevious?: () => void
  onNext?: () => void
  /** Said on the session itself, not on each span: who may read what it was about. */
  notice?: ReactNode
  /** Controls for the whole session, beside the format switch. */
  actions?: ReactNode
}) {
  const [tab, setTab] = useState<PeekTab>("preview")
  const [format, setFormat] = useState<Format>("formatted")
  const [navFraction, setNavFraction] = useState(NAV_DEFAULT_FRACTION)
  const [navView, setNavView] = useState<NavView>(readRememberedNavView)
  const [navCollapsed, setNavCollapsed] = useState(false)
  const [navQuery, setNavQuery] = useState("")
  // The rows a person opened or closed, against the default below, so a tool
  // call a live session adds later starts closed like the rest.
  const [toggledIds, setToggledIds] = useState<ReadonlySet<string>>(new Set())
  const bodyRef = useRef<HTMLDivElement>(null)
  const bodyBox = useRef<DOMRect | null>(null)
  const headingRef = useRef<HTMLHeadingElement>(null)
  const backRef = useRef<HTMLButtonElement>(null)
  const navRef = useRef<HTMLDivElement>(null)
  const loaded = trace.gateway !== undefined
  // Until the spans arrive, the list row's totals stand in for theirs.
  const fromSpans = summarizeTrace(trace)
  const summary =
    loaded || !trace.listed
      ? fromSpans
      : {
          ...fromSpans,
          ...trace.listed,
          totalTokens:
            trace.listed.promptTokens + trace.listed.completionTokens,
        }
  // Below md one pane shows at a time: picking a row (the session's included)
  // shows what it opened, and Back returns to the tree.
  const [selection, setSelection] = useState<{
    traceId: string
    id: string | null
    isDetailShown: boolean
  } | null>(() =>
    initialSpanId
      ? { traceId: trace.id, id: initialSpanId, isDetailShown: true }
      : null,
  )
  // Cleared whenever the peeked trace changes, so every other trace opens on its root.
  if (selection && selection.traceId !== trace.id) setSelection(null)
  const selectedId = selection?.id ?? null
  const isDetailShown = selection?.isDetailShown ?? false
  const setSelectedId = (id: string | null) => {
    setSelection({ traceId: trace.id, id, isDetailShown: true })
    onSpanChange?.(id ?? "")
  }
  const showTree = () =>
    setSelection({ traceId: trace.id, id: selectedId, isDetailShown: false })
  // Lives here, not in the chart, which unmounts while a call it opened is shown.
  const [cacheCall, setCacheCall] = useState<{
    traceId: string
    spanId: string
  } | null>(null)
  const cacheCallId = cacheCall?.traceId === trace.id ? cacheCall.spanId : null
  // Child effects run first, so the chart reads this before it is cleared.
  const [isReturning, setIsReturning] = useState(false)
  useEffect(() => {
    if (isReturning) setIsReturning(false)
  }, [isReturning])
  const observation =
    trace.observations.find((o) => o.id === selectedId) ?? null
  const gates = trace.gateway?.gates ?? []
  const blockedChecks = gates.reduce((sum, gate) => sum + stoppedBy(gate), 0)
  // Attributes only for a picked span, Gates only for a session a hook reported to.
  const tabs = ALL_TABS.filter(
    (t) =>
      (t.id !== "attributes" || observation) &&
      (t.id !== "gates" || gates.length > 0),
  )
  const parentIds = useMemo(
    () => [
      ...new Set(
        trace.observations
          .map((o) => o.parentObservationId)
          .filter((id): id is string => id !== null),
      ),
    ],
    [trace],
  )
  // A tool call and a group of gates start closed: their row says enough until
  // someone asks for more.
  const defaultCollapsed = useMemo(() => {
    const byId = new Map(trace.observations.map((o) => [o.id, o]))
    // Only a row whose children are all details of it, so a tool call another
    // agent made with work of its own under it never hides that work.
    const onlyDetails = new Map<string, boolean>()
    for (const o of trace.observations) {
      if (o.parentObservationId === null) continue
      onlyDetails.set(
        o.parentObservationId,
        (onlyDetails.get(o.parentObservationId) ?? true) && o.detail === true,
      )
    }
    return new Set(
      parentIds.filter((id) => {
        const row = byId.get(id)
        return (
          (row?.type === "TOOL" || row?.detail === true) &&
          onlyDetails.get(id) === true
        )
      }),
    )
  }, [trace, parentIds])
  const collapsedIds = useMemo(
    () =>
      new Set(
        parentIds.filter(
          (id) => defaultCollapsed.has(id) !== toggledIds.has(id),
        ),
      ),
    [parentIds, defaultCollapsed, toggledIds],
  )
  const setCollapsedIds = (collapsed: ReadonlySet<string>) =>
    setToggledIds(
      new Set(
        parentIds.filter(
          (id) => defaultCollapsed.has(id) !== collapsed.has(id),
        ),
      ),
    )
  const everythingCollapsed =
    parentIds.length > 0 && parentIds.every((id) => collapsedIds.has(id))
  // Opens a span from outside the tree (a gate, a gateway decision): selects it,
  // opens every collapsed parent above it and clears a search that hides it, then
  // scrolls it into view once that has rendered.
  const isRevealPending = useRef(false)
  const reveal = (spanId: string) => {
    const byId = new Map(trace.observations.map((o) => [o.id, o]))
    const ancestors = new Set<string>()
    let parent = byId.get(spanId)?.parentObservationId ?? null
    while (parent && !ancestors.has(parent)) {
      ancestors.add(parent)
      parent = byId.get(parent)?.parentObservationId ?? null
    }
    setCollapsedIds(
      new Set([...collapsedIds].filter((id) => !ancestors.has(id))),
    )
    setNavQuery("")
    setNavCollapsed(false)
    setTab("preview")
    setSelectedId(spanId)
    isRevealPending.current = true
  }
  useEffect(() => {
    if (!isRevealPending.current) return
    isRevealPending.current = false
    navRef.current
      ?.querySelector('[aria-current="true"]')
      ?.scrollIntoView({ block: "center" })
  })
  const toggleCollapsed = (id: string) =>
    setToggledIds((current) => {
      const next = new Set(current)
      if (!next.delete(id)) next.add(id)
      return next
    })
  const activeTab = tabs.some((t) => t.id === tab) ? tab : "preview"
  const shown = observation
    ? {
        name: observation.name,
        type: observation.type,
        timestamp:
          observation.timing === "unavailable"
            ? ""
            : new Date(
                Date.parse(trace.timestamp) + observation.startMs,
              ).toISOString(),
        latencyMs:
          observation.timing === "unavailable"
            ? undefined
            : observation.endMs - observation.startMs,
        totalCost: observation.cost ?? 0,
        promptTokens: observation.promptTokens ?? 0,
        completionTokens: observation.completionTokens ?? 0,
        cachedTokens: observation.cachedTokens ?? 0,
        cacheWriteTokens: observation.cacheWriteTokens ?? 0,
        totalTokens:
          (observation.promptTokens ?? 0) + (observation.completionTokens ?? 0),
      }
    : {
        name: trace.name,
        type: "TRACE" as const,
        timestamp: trace.timestamp,
        latencyMs: summary.latencyMs,
        // The total the session recorded, which At a glance heads its Cost
        // band with, rather than a sum of the spans on screen.
        totalCost: trace.gateway?.cost ?? trace.listed?.cost ?? 0,
        promptTokens: summary.promptTokens,
        completionTokens: summary.completionTokens,
        cachedTokens: summary.cachedTokens,
        cacheWriteTokens: summary.cacheWriteTokens,
        totalTokens: summary.totalTokens,
      }

  // A panel opened on a span opens the rows above it and brings it into view
  // once the spans arrive, as picking it from the panel would.
  const isSpanUnseen = useRef(initialSpanId !== "")
  useEffect(() => {
    if (!loaded || !isSpanUnseen.current || !initialSpanId) return
    isSpanUnseen.current = false
    reveal(initialSpanId)
  })

  // The pane swap below md moves focus with it, as ListDetail does. Only on a
  // change, and a no-op from md up, where the Back control is not displayed.
  const wasDetailShown = useRef(isDetailShown)
  useEffect(() => {
    if (wasDetailShown.current === isDetailShown) return
    wasDetailShown.current = isDetailShown
    if (isDetailShown) backRef.current?.focus()
    else
      navRef.current
        ?.querySelector<HTMLElement>('[aria-current="true"]')
        ?.focus()
  }, [isDetailShown])

  const clampNav = (fraction: number) =>
    Math.min(NAV_MAX_FRACTION, Math.max(NAV_MIN_FRACTION, fraction))

  // A span's model, unless it is named for it, and the session's: the one it
  // ran on, or how many, each named on hover.
  const models = !observation
    ? summary.models
    : observation.model && observation.model !== observation.name
      ? [observation.model]
      : []
  // Formatted or Raw changes only stored content that has a formatted form, so
  // the switch shows where some is on screen: the picked span's, or any span's
  // on the log, which opens them all.
  const isFormatShown =
    activeTab === "log"
      ? trace.observations.some(
          (o) =>
            hasFormattedForm(o.input) ||
            hasFormattedForm(o.output) ||
            hasFormattedForm(o.gate?.evidence),
        )
      : activeTab === "preview" &&
        observation !== null &&
        !observation.gate &&
        (hasFormattedForm(observation.input) ||
          hasFormattedForm(observation.output))
  const navWidth = navCollapsed
    ? NAV_COLLAPSED
    : navView === "timeline"
      ? `max(${NAV_MIN}, calc(100% - ${DETAIL_MIN}))`
      : `min(max(${navFraction * 100}%, ${NAV_MIN}), calc(100% - ${DETAIL_MIN}))`

  return (
    <PeekPanel
      label={`Trace ${trace.name}`}
      kind="Trace"
      identity={
        <CopyableValue
          value={trace.id}
          label="trace ID"
          className="text-mono-caption"
          isTruncated
        />
      }
      noun="trace"
      recordKey={trace.id}
      focusRef={headingRef}
      onClose={onClose}
      onPrevious={onPrevious}
      onNext={onNext}
    >
      <div className="flex shrink-0 flex-col gap-2 px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="grid size-6 shrink-0 place-items-center">
            {observation ? (
              <TypeMark type={shown.type} className="size-5" />
            ) : (
              <ClientIcon trace={trace} type={shown.type} />
            )}
          </span>
          {/* Focused only by the panel opening, as ListDetail's landing column
              is, so it draws no ring: it is not a control. */}
          <h2
            ref={headingRef}
            tabIndex={-1}
            className="truncate text-title outline-none"
          >
            {shown.name}
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-mono-caption text-muted">
          {shown.timestamp ? (
            <span>{formatTraceTimestamp(shown.timestamp, true)}</span>
          ) : null}
          {!observation && trace.harness ? (
            <span>
              {trace.clientVersion
                ? `${trace.harness} ${trace.clientVersion}`
                : trace.harness}
            </span>
          ) : null}
          {/* Until the spans arrive there is nothing to measure, unless the
              list row said. */}
          {loaded || trace.listed ? (
            <span>
              {shown.latencyMs === undefined
                ? "Timing unavailable"
                : formatDuration(shown.latencyMs)}
            </span>
          ) : null}
          {shown.totalCost > 0 ? (
            <span>
              {formatMoney(shown.totalCost)}
              {!observation && trace.gateway?.servedBy?.unpriced
                ? ` · ${formatNumber(trace.gateway.servedBy.unpriced)} unpriced`
                : null}
            </span>
          ) : null}
          {shown.totalTokens > 0 ? (
            <Tooltip
              content={
                <Breakdown
                  rows={[
                    ["Input", formatNumber(shown.promptTokens)],
                    [
                      "Cached",
                      shown.promptTokens && shown.cachedTokens
                        ? formatPct(shown.cachedTokens / shown.promptTokens)
                        : undefined,
                    ],
                    [
                      "Written to the cache",
                      shown.cacheWriteTokens
                        ? formatNumber(shown.cacheWriteTokens)
                        : undefined,
                    ],
                    ["Output", formatNumber(shown.completionTokens)],
                  ]}
                />
              }
            >
              {(props) => (
                <button type="button" {...props} className={DOTTED}>
                  {formatNumber(shown.totalTokens)} tokens
                </button>
              )}
            </Tooltip>
          ) : null}
          {models.length === 1 ? <span>{models[0]}</span> : null}
          {models.length > 1 ? (
            <Tooltip
              content={
                <ul className="flex flex-col gap-0.5 text-mono-caption">
                  {models.map((name) => (
                    <li key={name}>{name}</li>
                  ))}
                </ul>
              }
            >
              {(props) => (
                <button type="button" {...props} className={DOTTED}>
                  {formatNumber(models.length)} models
                </button>
              )}
            </Tooltip>
          ) : null}
          {!observation && trace.gateway ? (
            <SessionCounts stats={trace.gateway.stats} />
          ) : null}
          {loaded || error
            ? null
            : PENDING_FIGURE_WIDTHS.map((width) => (
                <span key={width} className="flex items-center">
                  {"\u200b"}
                  <Skeleton className={`h-2.5 ${width}`} />
                </span>
              ))}
        </div>
      </div>

      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-4 py-2">
        <TabRow>
          {tabs.map(({ id, label }) => (
            <Tab
              key={id}
              isActive={activeTab === id}
              onPress={() => setTab(id)}
            >
              {label}
              {id === "gates" && blockedChecks > 0 ? (
                <>
                  {" "}
                  <span className="text-warning">{`· ${blockedChecks} blocked`}</span>
                </>
              ) : null}
            </Tab>
          ))}
        </TabRow>
        <div className="flex shrink-0 items-center gap-2">
          {actions}
          {isFormatShown ? (
            // Below md the tree takes the pane until a row is picked again,
            // and the span the switch is about is not on screen.
            <span
              className={
                activeTab === "preview" && !isDetailShown
                  ? "max-md:hidden"
                  : undefined
              }
            >
              <Segmented
                size="sm"
                label="Format"
                options={FORMAT_OPTIONS}
                value={format}
                onChange={(next) => setFormat(next as Format)}
              />
            </span>
          ) : null}
        </div>
      </div>

      {notice}

      <div ref={bodyRef} className="relative flex min-h-0 flex-1 overflow-auto">
        {error ? (
          <div className="flex-1 p-4">
            <ErrorBanner error={error} />
          </div>
        ) : !loaded ? (
          <div className="flex flex-1 flex-col gap-3 p-4">
            <Skeleton className="h-5 w-2/3" ariaLabel="Loading the spans" />
            <Skeleton className="h-5 w-1/2" />
            <Skeleton className="h-5 w-3/5" />
          </div>
        ) : activeTab === "log" ? (
          <LogView trace={trace} format={format} />
        ) : activeTab === "gates" ? (
          <GatesView gates={gates} onSelect={reveal} />
        ) : (
          <>
            <div
              ref={navRef}
              style={{ "--nav-width": navWidth } as React.CSSProperties}
              className={`relative shrink-0 flex-col border-border md:flex md:w-(--nav-width) md:border-r ${
                isDetailShown ? "hidden" : "flex w-full"
              }`}
            >
              <NavHeader
                isCollapsed={navCollapsed}
                onToggleCollapsed={() => setNavCollapsed((value) => !value)}
                query={navQuery}
                onQueryChange={setNavQuery}
                everythingCollapsed={everythingCollapsed}
                onToggleAll={() =>
                  setCollapsedIds(
                    everythingCollapsed ? new Set() : new Set(parentIds),
                  )
                }
                view={navView}
                onViewChange={(view) => {
                  setNavView(view)
                  rememberNavView(view)
                }}
              />
              {navCollapsed ? null : navView === "tree" ? (
                // The resize handle straddles the pane border and covers 6px inside it;
                // keep the scrollbar left of the handle so it stays grabbable.
                <div className="min-h-0 flex-1 overflow-auto md:mr-2">
                  <TraceTreeView
                    trace={trace}
                    selectedId={observation?.id ?? null}
                    onSelect={setSelectedId}
                    collapsed={collapsedIds}
                    onToggle={toggleCollapsed}
                    query={navQuery}
                  />
                </div>
              ) : (
                <TraceTimelineView
                  trace={trace}
                  selectedId={observation?.id ?? null}
                  onSelect={setSelectedId}
                  collapsed={collapsedIds}
                  query={navQuery}
                />
              )}
              <ResizeHandle
                label="Resize navigation pane"
                className={`-right-1.5 max-md:hidden ${navCollapsed || navView === "timeline" ? "hidden" : ""}`}
                onDragStart={() => {
                  bodyBox.current =
                    bodyRef.current?.getBoundingClientRect() ?? null
                }}
                onDrag={(clientX) => {
                  const box = bodyBox.current
                  if (box)
                    setNavFraction(clampNav((clientX - box.left) / box.width))
                }}
                onStep={(direction) =>
                  setNavFraction((value) =>
                    clampNav(value + direction * NAV_STEP),
                  )
                }
                valueNow={Math.round(navFraction * 100)}
                valueMin={NAV_MIN_FRACTION * 100}
                valueMax={NAV_MAX_FRACTION * 100}
              />
            </div>
            <div
              className={`min-w-0 flex-1 flex-col gap-4 overflow-auto otari-gutter py-4 md:flex md:min-w-[22.5rem] ${
                isDetailShown ? "flex" : "hidden"
              }`}
            >
              <div className="-mx-4 -mt-4 border-b border-border px-2 py-1 md:hidden">
                <Button ref={backRef} className="min-h-11" onPress={showTree}>
                  <FiChevronLeft aria-hidden="true" className="size-4" />
                  Back to the spans
                </Button>
              </div>
              {observation && trace.gateway ? (
                <div className="-mx-4 -mt-4 border-b border-border px-2 py-1 max-md:hidden">
                  <Button
                    size="sm"
                    onPress={() => {
                      setIsReturning(true)
                      setSelectedId(null)
                    }}
                  >
                    <FiChevronLeft aria-hidden="true" className="size-4" />
                    Back to the session
                  </Button>
                </div>
              ) : null}
              {activeTab === "attributes" && observation ? (
                <Attributes trace={trace} observation={observation} />
              ) : !observation && trace.gateway ? (
                <GatewayPanel
                  gateway={trace.gateway}
                  trace={trace}
                  onSelect={reveal}
                  cacheCallId={cacheCallId}
                  onCacheCallChange={(spanId) =>
                    setCacheCall({ traceId: trace.id, spanId })
                  }
                  isReturning={isReturning}
                />
              ) : observation?.gate ? (
                <GateCard gate={observation.gate} />
              ) : observation ? (
                <>
                  {observation.requestGroupId &&
                  observation.timing !== "unavailable" ? (
                    <GatewayCall
                      key={observation.id}
                      context={agentContext(trace, observation)}
                      attemptId={observation.id}
                      requestGroupId={observation.requestGroupId}
                      startMs={
                        Date.parse(trace.timestamp) + observation.startMs
                      }
                      endMs={Date.parse(trace.timestamp) + observation.endMs}
                      failure={observation.failure}
                      summary={
                        observation.explain ? (
                          <ExplainCard explanation={observation.explain} />
                        ) : null
                      }
                    />
                  ) : observation.explain ? (
                    <ExplainCard explanation={observation.explain} />
                  ) : null}
                  {observation.estimate ? (
                    <CostCard cost={observation.estimate} />
                  ) : null}
                  {observation.searchCharge ? (
                    <SearchChargeCard charge={observation.searchCharge} />
                  ) : null}
                  {observation.searchChargeLines ? (
                    <SearchChargeLinesCard
                      lines={observation.searchChargeLines}
                    />
                  ) : null}
                  <PreviewBody
                    input={observation.input}
                    output={observation.output}
                    noInput={observation.noInput}
                    statusMessage={
                      observation.failure && observation.requestGroupId
                        ? undefined
                        : observation.statusMessage
                    }
                    level={observation.level}
                    format={format}
                  />
                </>
              ) : null}
            </div>
          </>
        )}
      </div>
    </PeekPanel>
  )
}
