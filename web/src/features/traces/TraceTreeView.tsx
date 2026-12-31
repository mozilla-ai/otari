import {
  type CSSProperties,
  type KeyboardEvent,
  useEffect,
  useMemo,
  useState,
} from "react"
import { FiChevronRight } from "react-icons/fi"

import { IconButton } from "@/design-system/actions/IconButton"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { TeeMarker } from "@/features/activity/TeeMarker"
import {
  formatMoney,
  formatNumber,
  formatUnitRate,
} from "@/shared/helpers/format"
import { providerDisplayName as providerName } from "@/shared/helpers/providers"

import { ExtraCost } from "./ExtraCost"
import {
  formatDuration,
  formatObservationDuration,
  observationDurationMs,
} from "./format"
import { LevelChip } from "./LevelChip"
import { OBSERVATION_TYPES, TypeMark } from "./observationTypes"
import { RoutingChip } from "./RoutingChip"
import { offeringProvider } from "./routing"
import { moveRowFocus } from "./rowFocus"
import { matchesSearch } from "./search"
import {
  buildTree,
  type FlatItem,
  flattenTreeOrder,
  listOrder,
  type TreeNode,
} from "./tree"
import { type Observation, summarizeTrace, type Trace } from "./types"

function Metrics({
  durationMs,
  cost,
  tokens,
  estimate,
  searchCharge,
  provider,
  extra,
  firstChoice,
  noPrice = false,
}: {
  /** The provider that served a model request, beside its cost. */
  provider?: string
  /** What a request cost over its first choice's rates. */
  extra?: number
  firstChoice?: string | null
  /** A served request with no price on file. */
  noPrice?: boolean
  durationMs?: number
  cost: number
  tokens: number
  /** An estimated cost, marked as one. */
  estimate?: number
  /** What settlement charged for one search, shown apart from any cost. */
  searchCharge?: number
}) {
  if (
    durationMs !== undefined &&
    durationMs <= 0 &&
    !cost &&
    !tokens &&
    !estimate &&
    !searchCharge &&
    !noPrice
  )
    return null
  return (
    <span className="flex min-w-0 items-center gap-x-3 overflow-hidden text-mono-caption whitespace-nowrap text-muted *:shrink-0">
      {durationMs === undefined ? (
        <span>Timing unavailable</span>
      ) : durationMs > 0 ? (
        <span>{formatDuration(durationMs)}</span>
      ) : null}
      {noPrice ? (
        <span>no price</span>
      ) : cost ? (
        <span>{formatMoney(cost)}</span>
      ) : estimate ? (
        <span>≈ {formatMoney(estimate)}</span>
      ) : tokens ? (
        <span>{formatNumber(tokens)} tokens</span>
      ) : null}
      {extra !== undefined && extra > 0 ? (
        <ExtraCost
          value={extra}
          firstChoice={firstChoice ?? null}
          className="max-sm:hidden @max-[13rem]:hidden"
        />
      ) : null}
      {searchCharge ? <span>search {formatUnitRate(searchCharge)}</span> : null}
      {provider ? (
        <span className="min-w-0 shrink! truncate">{provider}</span>
      ) : null}
    </span>
  )
}

// A model request names the provider that served it, and a request that left
// its first choice for more money says how much more.
function routingMetrics(obs: Observation) {
  const extra = obs.routing?.extra ?? undefined
  return {
    provider:
      obs.type === "GENERATION"
        ? obs.provider && providerName(obs.provider)
        : undefined,
    extra: extra !== undefined && extra > 0 ? extra : undefined,
    firstChoice: obs.routing?.firstChoice
      ? offeringProvider(obs.routing.firstChoice)
      : null,
    noPrice: obs.noPrice ?? false,
  }
}

// On a phone or in a narrow pane the difference rides the name line, so the
// metrics line never clips it.
function NameLineExtra({ obs }: { obs: Observation }) {
  const { extra, firstChoice } = routingMetrics(obs)
  return extra !== undefined ? (
    <ExtraCost
      value={extra}
      firstChoice={firstChoice}
      className="ml-auto hidden shrink-0 max-sm:inline @max-[13rem]:inline"
    />
  ) : null
}

// The row's button spans everything but the chevron, so the gutter and the type
// mark open the span too.
const ROW =
  "otari-trace-ring flex min-h-11 min-w-0 flex-1 items-stretch text-left"
const TEXT =
  "@container flex min-w-0 flex-1 flex-col justify-center py-0.5 pr-1 pl-2"

// A level indents 16px: an 8px elbow plus half a 16px mark, so every connector
// runs through the center of its parent's mark and meets its own at mid-height.
const MARK =
  "relative flex w-4 shrink-0 items-center justify-center self-stretch"

// Holds a childless row's text where a chevron would be, so names align.
const CHEVRON_SLOT = <span aria-hidden="true" className="size-11 shrink-0" />

// Rows that arrive together enter 45ms apart, capped so a whole turn still lands
// in about a third of a second.
const ARRIVAL_STAGGER_MS = 45
const ARRIVAL_STAGGER_ROWS = 6
// Longer than the wash plus the largest stagger.
const ARRIVAL_MS = 1_000
const NO_ARRIVALS: ReadonlyMap<string, number> = new Map()

function settledOn(traceId: string, roots: TreeNode[]) {
  return {
    traceId,
    known: new Set(flattenTreeOrder(roots).map(({ node }) => node.obs.id)),
    arrivals: NO_ARRIVALS,
  }
}

// The rows a live session added since the panel opened on it, each with its place
// in the order its batch enters. What is there when the panel opens, or when a
// session's spans first load, is not news, and neither is a new row that wraps
// rows already on screen: the first turn row only appears once a second turn
// does. Only `shown` rows can arrive, so one that lands under a collapsed parent
// or behind a search does not enter when it is revealed. Arrivals clear once
// their entrance has played.
function useArrivals(
  traceId: string,
  roots: TreeNode[],
  shown: FlatItem[],
): ReadonlyMap<string, number> {
  const [state, setState] = useState(() => settledOn(traceId, roots))
  if (state.traceId !== traceId) {
    setState(settledOn(traceId, roots))
  } else {
    const fresh = flattenTreeOrder(roots)
      .map(({ node }) => node)
      .filter((node) => !state.known.has(node.obs.id))
    if (fresh.length > 0) {
      const news =
        state.known.size === 0
          ? []
          : shown
              .map(({ node }) => node)
              .filter(
                (node) =>
                  !state.known.has(node.obs.id) &&
                  node.children.every(
                    (child) => !state.known.has(child.obs.id),
                  ),
              )
      // A batch landing while the last one still plays joins it, so neither is cut short.
      setState({
        traceId,
        known: new Set([...state.known, ...fresh.map((node) => node.obs.id)]),
        arrivals: new Map([
          ...state.arrivals,
          ...news.map((node, slot) => [node.obs.id, slot] as const),
        ]),
      })
    }
  }
  useEffect(() => {
    if (state.arrivals.size === 0) return
    const timer = window.setTimeout(
      () => setState((current) => ({ ...current, arrivals: NO_ARRIVALS })),
      ARRIVAL_MS,
    )
    return () => window.clearTimeout(timer)
  }, [state.arrivals])
  return state.arrivals
}

/** What a screen reader announces for a span's row, in the tree and in search. */
function rowLabel(obs: Observation) {
  const state = [
    obs.chip?.label,
    obs.recoveredLabel,
    obs.fellBack ? "Fallback" : obs.routing?.move,
    obs.noPrice ? "no price" : null,
    !obs.noPrice && !obs.cost && obs.estimate?.total
      ? `estimated ${formatMoney(obs.estimate.total)}`
      : null,
  ]
    .filter(Boolean)
    .join(", ")
  return `${OBSERVATION_TYPES[obs.type].label}, ${obs.name}${state ? `, ${state}` : ""}${obs.executor === "provider" ? ", provider-run" : ""}${obs.isPrivate ? ", TEE" : ""}, ${formatObservationDuration(obs)}`
}

function DropLine() {
  return (
    <span
      aria-hidden="true"
      className="absolute top-[calc(50%+0.625rem)] bottom-0 left-1/2 border-l border-border"
    />
  )
}

// A row of its own, so picking a span re-renders the two rows whose highlight
// moves rather than every row of a long session.
function TreeRow({
  item: { node, treeLines, isLast },
  isOpen,
  isSelected,
  isTabStop,
  arrival,
  onSelect,
  onToggle,
}: {
  item: FlatItem
  isOpen: boolean
  isSelected: boolean
  isTabStop: boolean
  /** The row's place in the batch that just arrived; absent for one that was already there. */
  arrival?: number
  onSelect: (observationId: string) => void
  onToggle: (observationId: string) => void
}) {
  const { obs } = node
  const hasChildren = node.children.length > 0
  const tokens = (obs.promptTokens ?? 0) + (obs.completionTokens ?? 0)
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    // Right opens a parent and Left closes it, so the chevrons need no
    // tab stops of their own.
    if (
      hasChildren &&
      (event.key === "ArrowRight" || event.key === "ArrowLeft") &&
      isOpen === (event.key === "ArrowLeft")
    ) {
      event.preventDefault()
      onToggle(obs.id)
      return
    }
    moveRowFocus(event)
  }
  return (
    <li
      className={`flex ${isSelected ? "bg-primary-subtle" : "hover:bg-surface-alt"} ${arrival === undefined ? "" : "otari-trace-arrive"}`}
      style={
        arrival === undefined
          ? undefined
          : ({
              "--arrive-delay": `${Math.min(arrival, ARRIVAL_STAGGER_ROWS) * ARRIVAL_STAGGER_MS}ms`,
            } as CSSProperties)
      }
    >
      <button
        type="button"
        data-trace-row
        tabIndex={isTabStop ? 0 : -1}
        aria-current={isSelected ? "true" : undefined}
        aria-label={rowLabel(obs)}
        onClick={() => onSelect(obs.id)}
        onKeyDown={onKeyDown}
        className={`${ROW} pl-6`}
      >
        {treeLines.map((continues, level) => (
          <span
            key={level}
            aria-hidden="true"
            className={`w-4 shrink-0 ${continues ? "border-l border-border" : ""}`}
          />
        ))}
        <span aria-hidden="true" className="relative w-2 shrink-0">
          <span className="absolute top-0 left-0 h-1/2 w-1.5 border-b border-l border-border" />
          {!isLast ? (
            <span className="absolute top-1/2 bottom-0 left-0 border-l border-border" />
          ) : null}
        </span>
        <span className={MARK}>
          <TypeMark type={obs.type} />
          {hasChildren && isOpen ? <DropLine /> : null}
        </span>
        <span className={TEXT}>
          <span className="flex min-w-0 items-center gap-2">
            <span className="truncate text-body">{obs.name}</span>
            {obs.isPrivate ? <TeeMarker /> : null}
            <LevelChip
              level={obs.level}
              returnedError={obs.returnedError}
              chip={obs.chip}
              failure={obs.recoveredLabel}
            />
            <RoutingChip obs={obs} />
            <NameLineExtra obs={obs} />
          </span>
          <Metrics
            durationMs={observationDurationMs(obs)}
            cost={obs.cost ?? 0}
            tokens={tokens}
            estimate={obs.estimate?.total}
            searchCharge={obs.searchCharge?.amount}
            {...routingMetrics(obs)}
          />
          {obs.executor === "provider" ? (
            <span className="text-caption">provider-run</span>
          ) : null}
        </span>
      </button>
      {hasChildren ? (
        <span className="otari-toolbar flex shrink-0 items-center">
          <IconButton
            label={isOpen ? "Collapse" : "Expand"}
            size="sm"
            aria-expanded={isOpen}
            excludeFromTabOrder
            className="shrink-0"
            onPress={() => onToggle(obs.id)}
          >
            <FiChevronRight
              aria-hidden="true"
              className={`size-3.5 transition-transform duration-150 ease-smooth motion-reduce:transition-none ${isOpen ? "rotate-90" : ""}`}
            />
          </IconButton>
        </span>
      ) : (
        CHEVRON_SLOT
      )}
    </li>
  )
}

// A search match, a row of its own for the same reason as TreeRow.
function SearchRow({
  obs,
  isSelected,
  isTabStop,
  onSelect,
}: {
  obs: Observation
  isSelected: boolean
  isTabStop: boolean
  onSelect: (observationId: string) => void
}) {
  return (
    <li>
      <button
        type="button"
        data-trace-row
        tabIndex={isTabStop ? 0 : -1}
        aria-current={isSelected ? "true" : undefined}
        aria-label={rowLabel(obs)}
        onClick={() => onSelect(obs.id)}
        onKeyDown={moveRowFocus}
        className={`otari-trace-ring flex min-h-11 w-full items-center gap-1 px-4 text-left ${isSelected ? "bg-primary-subtle" : "hover:bg-surface-alt"}`}
      >
        <span className={MARK}>
          <TypeMark type={obs.type} />
        </span>
        <span className="@container flex min-w-0 flex-1 flex-col py-0.5 pl-2">
          <span className="flex min-w-0 items-center gap-2">
            <span className="truncate text-body">{obs.name}</span>
            {obs.isPrivate ? <TeeMarker /> : null}
            <LevelChip
              level={obs.level}
              returnedError={obs.returnedError}
              chip={obs.chip}
              failure={obs.recoveredLabel}
            />
            <RoutingChip obs={obs} />
            <NameLineExtra obs={obs} />
          </span>
          <Metrics
            durationMs={observationDurationMs(obs)}
            cost={obs.cost ?? 0}
            tokens={(obs.promptTokens ?? 0) + (obs.completionTokens ?? 0)}
            estimate={obs.estimate?.total}
            searchCharge={obs.searchCharge?.amount}
            {...routingMetrics(obs)}
          />
          {obs.executor === "provider" ? (
            <span className="text-caption">provider-run</span>
          ) : null}
        </span>
      </button>
    </li>
  )
}

export function TraceTreeView({
  trace,
  selectedId,
  onSelect,
  collapsed,
  onToggle,
  query,
}: {
  trace: Trace
  selectedId: string | null
  onSelect: (observationId: string | null) => void
  collapsed: ReadonlySet<string>
  onToggle: (observationId: string) => void
  query: string
}) {
  const roots = useMemo(() => buildTree(trace.observations), [trace])
  const items = useMemo(
    () => flattenTreeOrder(roots, collapsed),
    [roots, collapsed],
  )
  const summary = summarizeTrace(trace)
  const arrivals = useArrivals(trace.id, roots, query.trim() ? [] : items)

  // A query turns the tree into a flat list of the matches: while searching, a
  // match's ancestors are in the way rather than context.
  if (query.trim()) {
    const matches = listOrder(trace.observations).filter((obs) =>
      matchesSearch(obs, query),
    )
    if (matches.length === 0) {
      return <EmptyMessage>No spans match this search.</EmptyMessage>
    }
    const tabStop = matches.some((obs) => obs.id === selectedId)
      ? selectedId
      : matches[0].id
    return (
      <ul
        aria-label="Search results"
        data-trace-rows
        className="flex flex-col py-1"
      >
        {matches.map((obs) => (
          <SearchRow
            key={obs.id}
            obs={obs}
            isSelected={selectedId === obs.id}
            isTabStop={tabStop === obs.id}
            onSelect={onSelect}
          />
        ))}
      </ul>
    )
  }

  // The open row takes Tab; one hidden under a collapsed parent hands it to the
  // session row.
  const tabStop = items.some(({ node }) => node.obs.id === selectedId)
    ? selectedId
    : null

  return (
    <ul aria-label="Spans" data-trace-rows className="flex flex-col py-1">
      <li
        className={`flex ${selectedId === null ? "bg-primary-subtle" : "hover:bg-surface-alt"}`}
      >
        <button
          type="button"
          data-trace-row
          tabIndex={tabStop === null ? 0 : -1}
          aria-current={selectedId === null ? "true" : undefined}
          aria-label={`Trace, ${trace.name}, ${formatDuration(summary.latencyMs)}`}
          onClick={() => onSelect(null)}
          onKeyDown={moveRowFocus}
          className={`${ROW} pl-4`}
        >
          <span className={MARK}>
            <TypeMark type="TRACE" />
            {items.length > 0 ? <DropLine /> : null}
          </span>
          <span className={TEXT}>
            <span className="truncate text-body">{trace.name}</span>
            <Metrics
              durationMs={summary.latencyMs}
              cost={trace.gateway?.cost ?? 0}
              tokens={summary.totalTokens}
            />
          </span>
        </button>
        {CHEVRON_SLOT}
      </li>

      {items.map((item) => (
        <TreeRow
          key={item.node.obs.id}
          item={item}
          isOpen={!collapsed.has(item.node.obs.id)}
          isSelected={selectedId === item.node.obs.id}
          isTabStop={tabStop === item.node.obs.id}
          arrival={arrivals.get(item.node.obs.id)}
          onSelect={onSelect}
          onToggle={onToggle}
        />
      ))}
    </ul>
  )
}
