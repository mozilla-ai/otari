import { Link, useNavigate } from "@tanstack/react-router"
import { type ReactNode, useId, useState } from "react"
import { formatMoney, formatUsdCompact } from "@/shared/helpers/format"
import { grown, risen, useDrawn } from "./arrival"
import { fillOf, inkOf, type Lane } from "./lanes"
import type { Bin, Ledger } from "./ledger"
import {
  Dot,
  GridLines,
  GridWords,
  Plot,
  type Pointing,
  Stubs,
  Uncovered,
} from "./Plot"
import { gridOf, half, heightAt, type Point, pileWidth, smooth } from "./paths"
import { axisOf, binName, type Period, placeOf, shortDay } from "./period"
import { type Block, blockAt, blockPath, pileOf } from "./piles"
import { nameOf, type SessionRow, traceOf } from "./sessions"
import { clock, dayMonth } from "./time"
import { useSize } from "./useSize"
import { capital, clocked } from "./words"

export const LEAST = 288
/** Under the plot, for the words of its axis. */
export const UNDER = 28
/** Over the curve, for the words on the line where the money stops. */
const HEAD = 24
/** Under the curve, before the tallest bar begins. */
const BETWEEN = 34

/** How tall the bars may be: room to cut them into sessions, and most of it left for the curve. */
const barsRoom = (height: number) =>
  Math.round(Math.max(76, Math.min(150, height * 0.28)))

export interface Stop {
  at: number
  label: string
}

/** Totals by place, a place being a count of bins. */
export type Curve = [place: number, total: number][]

export const totalAt = (curve: Curve, place: number) => {
  const next = curve.findIndex(([at]) => at >= place)
  if (next < 0) return curve[curve.length - 1]?.[1] ?? 0
  if (next === 0) return curve[0][1]
  const [[from, low], [to, high]] = [curve[next - 1], curve[next]]
  return low + ((place - from) / (to - from || 1)) * (high - low)
}

/** What was spent, running up over the stretch before it, and where that is heading. */
export function SpendChart({
  period,
  bins,
  curve,
  before,
  ahead,
  stop,
  cap,
  now,
  ledger,
  sessionsOf,
  lit,
  picked,
  pointing,
}: {
  period: Period
  bins: Bin[]
  curve: Curve
  before: Curve | null
  ahead: Curve | null
  /** When the money or the limit is reached. */
  stop: Stop | undefined
  /** The limit on the stretch. */
  cap: number | undefined
  now: number
  ledger: Ledger
  /** The sessions of each bin. */
  sessionsOf: SessionRow[][]
  /** The model pointed at in the list beside it, or -1. */
  lit: number
  /** The bin everything else is showing, or -1. */
  picked: number
  pointing: Pointing
}) {
  const [{ width, height: room }, ref] = useSize()
  const height = Math.max(LEAST, room - UNDER)
  const id = useId()
  const navigate = useNavigate()
  const [block, setBlock] = useState(-1)
  const { models } = ledger
  const tall = barsRoom(height)
  /** Where the curve stands. */
  const ground = height - tall - BETWEEN
  const count = period.edges.length - 1
  const place = placeOf(period.edges, now)
  const spent = curve[curve.length - 1][1]
  const most = Math.max(
    spent,
    before?.[before.length - 1][1] ?? 0,
    ahead?.[ahead.length - 1][1] ?? 0,
  )
  const top = Math.max(most, cap && cap < most * 1.5 ? cap : 0) * 1.06 || 1
  const x = (at: number) => (at / count) * width
  const y = (value: number) => ground - (value / top) * (ground - HEAD)
  const pointsOf = (of: Curve) =>
    of.map(([at, value]): Point => [x(at), y(value)])
  const points = pointsOf(curve)
  const line = smooth(points)
  const drawn = useDrawn()
  const front = place * drawn.front
  const tallest = Math.max(1e-9, ...bins.map((one) => one.cost))
  const bar = pileWidth(width, count)
  const middle = (i: number) => x(i + 0.5)
  const leftOf = (i: number) => Math.round(middle(i) - bar / 2)
  const piles = bins.map((one, i) =>
    pileOf(sessionsOf[i], (one.cost / tallest) * tall),
  )
  /** A bar as far as it has risen, or only what one model cost of each block. */
  const pathOf = (i: number, only = -1, isSmall?: boolean) => {
    const pile = piles[i]
    const full = pile[pile.length - 1]?.to ?? 0
    const share = full ? grown(full, risen(drawn, i, piles.length)) / full : 0
    return pile
      .map((one, n) => {
        const isTop = n === pile.length - 1
        if (isSmall !== undefined && isSmall !== one.rows.length > 1) return ""
        if (only < 0)
          return blockPath(one, isTop, leftOf(i), bar, height, share)
        const cost = one.rows.reduce(
          (sum, row) => sum + (row.byModel.get(only) ?? 0),
          0,
        )
        const to = one.from + (cost / one.cost) * (one.to - one.from)
        return blockPath(
          { from: one.from, to },
          isTop || cost < one.cost,
          leftOf(i),
          bar,
          height,
          share,
        )
      })
      .join("")
  }
  const grid = gridOf(top)
  // The money stops as the line that says so gets there.
  const isStopped =
    drawn.isWhole ||
    (stop !== undefined &&
      place + (count - place) * drawn.ahead >= placeOf(period.edges, stop.at))
  const stopped = `transition-opacity duration-300 ease-out motion-reduce:transition-none ${isStopped ? "" : "opacity-0"}`
  const stopX = stop ? half(x(placeOf(period.edges, stop.at))) : 0
  const { bin } = pointing
  const isPointed = bin >= 0 && bin < bins.length
  // The day so far is pointed at where it has got to.
  const spot = isPointed ? Math.min(bin + 1, place) : 0
  const pointed = isPointed ? piles[bin][block] : undefined
  const own = pointed?.rows.length === 1 ? pointed.rows[0] : undefined
  const peak = bins.findIndex((one) => one.cost === tallest)
  const isDaily = period.id !== "today"
  const ticks = axisOf(period, width)
  if (stop && isStopped) {
    const at = placeOf(period.edges, stop.at)
    const label = isDaily ? shortDay(stop.at) : ""
    if (label) {
      const isClear = (other: number) =>
        Math.abs(x(other) - x(at)) > (other === count ? 80 : 56)
      const kept = ticks.filter((one) => isClear(one.place))
      ticks.splice(0, ticks.length, ...kept)
      if (isClear(place)) ticks.push({ place: at, label, isLate: true })
    }
  }

  return (
    <div ref={ref} className="relative min-h-[316px] flex-1">
      <div className="absolute inset-0">
        <Plot
          label={`Spent, ${period.name.toLowerCase()}`}
          said={
            own
              ? `${nameOf(own, ledger).filter(Boolean).join(" ")}, ${clock(own.start)}: ${formatMoney(own.cost)}, press Enter to open in Traces`
              : isPointed
                ? `${binName(period, bin)}: ${formatMoney(bins[bin].cost)}, ${formatMoney(totalAt(curve, spot))} so far`
                : `${formatMoney(spent)} so far`
          }
          width={width}
          height={height}
          bins={count}
          drawn={bins.length}
          now={place}
          nowName={isDaily ? "Today" : "Now"}
          ticks={ticks}
          pointing={pointing}
          blocks={{
            at: block,
            count: (at) => piles[at]?.length ?? 0,
            under: (at, down) => blockAt(piles[at], height - down),
            onPoint: setBlock,
            onOpen: () => {
              if (own) {
                void navigate({
                  to: "/traces",
                  search: traceOf(own, ledger),
                })
              } else pointing.onPick?.(bin)
            },
          }}
          over={
            own && pointed ? (
              // What the pointer is on is a link itself, so it opens in a new tab too.
              <Link
                to="/traces"
                search={traceOf(own, ledger)}
                tabIndex={-1}
                aria-hidden
                className="absolute"
                style={{
                  left: x(bin),
                  width: width / count,
                  top: height - pointed.to - 6,
                  height: pointed.to - pointed.from + 6,
                }}
                onClick={(event) => event.stopPropagation()}
              />
            ) : null
          }
        >
          <defs>
            <linearGradient
              id={`${id}fill`}
              gradientUnits="userSpaceOnUse"
              x1={0}
              x2={0}
              y1={y(spent)}
              y2={ground}
            >
              <stop
                className="[stop-color:var(--color-chart-cat-1)]"
                stopOpacity={0.42}
              />
              <stop
                offset={0.45}
                className="[stop-color:var(--color-chart-cat-1)]"
                stopOpacity={0.15}
              />
              <stop
                offset={1}
                className="[stop-color:var(--color-chart-cat-1)]"
                stopOpacity={0}
              />
            </linearGradient>
            <linearGradient id={`${id}fade`}>
              <stop stopColor="white" stopOpacity={0.6} />
              <stop offset={1} stopColor="white" stopOpacity={0.05} />
            </linearGradient>
            <pattern
              id={`${id}hatch`}
              width={7}
              height={7}
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(30)"
            >
              <path d="M0.5 0V7" className="stroke-attention" />
            </pattern>
            <mask id={`${id}mask`}>
              <rect
                x={stopX}
                width={Math.max(0, width - stopX)}
                height={height}
                fill={`url(#${id}fade)`}
              />
            </mask>
          </defs>
          <g data-arrives>
            <GridLines lines={grid} y={y} width={width} />
          </g>
          {picked >= 0 || isPointed ? (
            <rect
              x={x(picked >= 0 ? picked : bin)}
              width={width / count}
              y={HEAD}
              height={height - HEAD}
              className="fill-surface-subtle"
            />
          ) : null}
          {stop && stopX < width ? (
            <rect
              x={stopX}
              y={HEAD}
              width={width - stopX}
              height={height - HEAD}
              fill={`url(#${id}hatch)`}
              className={stopped}
              mask={`url(#${id}mask)`}
            />
          ) : null}
          {cap && cap < top ? (
            <g data-arrives>
              <path
                d={`M0 ${half(y(cap))}H${width}`}
                className="stroke-attention"
                strokeDasharray="2 4"
              />
              <text
                x={0}
                y={Math.round(y(cap)) - 5}
                className="text-mono-micro fill-attention"
              >
                Limit {formatUsdCompact(cap)}
              </text>
            </g>
          ) : null}
          {before ? (
            <g data-arrives>
              <path
                d={smooth(pointsOf(before))}
                fill="none"
                strokeWidth={1.5}
                className="stroke-chart-cat-other opacity-70"
              />
            </g>
          ) : null}
          {line ? (
            <Uncovered id={`${id}area`} drawn={drawn.front} to={x(place)}>
              <path
                d={`${line}V${ground}H0z`}
                fill={`url(#${id}fill)`}
                className={lit >= 0 ? "opacity-40" : ""}
              />
            </Uncovered>
          ) : null}
          <Stubs
            bars={bins.length}
            x={middle}
            bar={bar}
            foot={height}
            drawn={drawn}
          />
          <path
            d={`M0 ${ground + 0.5}H${width}`}
            className="stroke-border-subtle"
          />
          <path
            d={piles.map((_, i) => pathOf(i, -1, false)).join("")}
            className={`fill-chart-cat-1 ${lit >= 0 ? "opacity-30" : pointed ? "opacity-50" : "opacity-80"}`}
          />
          <path
            d={piles.map((_, i) => pathOf(i, -1, true)).join("")}
            className="fill-chart-cat-1 opacity-30"
          />
          {pointed ? (
            <path
              d={blockPath(
                pointed,
                block === piles[bin].length - 1,
                leftOf(bin),
                bar,
                height,
                1,
              )}
              className="fill-foreground"
            />
          ) : null}
          {lit >= 0 ? (
            <path
              d={piles.map((_, i) => pathOf(i, lit)).join("")}
              className={inkOf(lit)}
            />
          ) : null}
          <path
            d={`M${half(x(front))} ${heightAt(points, x(front))}V${height}`}
            className="stroke-border-strong"
          />
          {ahead ? (
            <Uncovered
              id={`${id}ahead`}
              drawn={drawn.ahead}
              from={x(place)}
              to={width}
            >
              <path
                d={smooth(pointsOf(ahead))}
                fill="none"
                strokeWidth={1.5}
                strokeDasharray="3 4"
                className="stroke-chart-cat-1"
              />
            </Uncovered>
          ) : null}
          <Uncovered id={`${id}line`} drawn={drawn.front} to={x(place)}>
            <path
              d={line}
              fill="none"
              strokeWidth={2}
              strokeLinecap="round"
              className="stroke-chart-cat-1"
            />
          </Uncovered>
          {stop && stopX < width ? (
            <path
              d={`M${stopX} 0V${height + 6}`}
              className={`stroke-attention ${stopped}`}
            />
          ) : null}
          <g data-arrives>
            <GridWords lines={grid} y={y} say={formatUsdCompact} />
          </g>
          {peak >= 0 && !isPointed && isDaily && spent > 0 ? (
            <text
              x={Math.min(x(peak + 0.5), width - 28)}
              y={height - tall - 7}
              textAnchor="middle"
              className={`text-mono-micro fill-(--color-text-muted) transition-opacity duration-300 ease-out motion-reduce:transition-none ${drawn.front > 0.99 ? "" : "opacity-0"}`}
            >
              {period.id === "all"
                ? dayMonth(period.edges[peak])
                : shortDay(period.edges[peak])}{" "}
              {formatUsdCompact(tallest >= 10 ? Math.round(tallest) : tallest)}
            </text>
          ) : null}
          {isPointed ? (
            <path
              d={`M${half(x(spot))} ${HEAD}V${height}`}
              className="stroke-control-border"
            />
          ) : null}
          {before ? (
            <Dot
              x={x(isPointed ? spot : front)}
              y={
                isPointed
                  ? y(totalAt(before, spot))
                  : heightAt(pointsOf(before), x(front))
              }
              radius={3}
              className="fill-chart-cat-other"
            />
          ) : null}
          <Dot
            x={x(isPointed ? spot : front)}
            y={isPointed ? y(totalAt(curve, spot)) : heightAt(points, x(front))}
            radius={4}
            className="fill-chart-cat-1"
          />
        </Plot>
        {stop && stopX < width ? (
          <span
            className={`pointer-events-none absolute top-0 text-caption whitespace-nowrap text-attention ${stopped}`}
            style={
              stopX > width - 120
                ? { right: width - stopX + 8 }
                : { left: stopX + 8 }
            }
          >
            {stop.label}
          </span>
        ) : null}
        {pointed ? (
          <SessionReading
            block={pointed}
            ledger={ledger}
            isDaily={isDaily}
            x={x(spot)}
            width={width}
          />
        ) : isPointed ? (
          <Reading
            title={binName(period, bin)}
            bin={bins[bin]}
            models={models}
            total={totalAt(curve, spot)}
            before={
              before
                ? { name: period.before, total: totalAt(before, spot) }
                : null
            }
            x={x(spot)}
            width={width}
          />
        ) : null}
      </div>
    </div>
  )
}

const CARD = 236

/** What one bin came to, beside the line that points at it. */
function Reading({
  title,
  bin,
  models,
  total,
  before,
  x,
  width,
}: {
  title: string
  bin: Bin
  models: Lane[]
  total: number
  before: { name: string; total: number } | null
  x: number
  width: number
}) {
  const top = [...bin.byModel]
    .filter(([, cost]) => cost > 0)
    .sort((a, b) => b[1] - a[1])
  return (
    <Card x={x} width={width}>
      <Line name={title} value={formatMoney(bin.cost)} isStrong />
      {top.slice(0, 3).map(([lane, cost]) => (
        <Line
          key={lane}
          name={models[lane]?.name ?? "Other"}
          swatch={fillOf(lane)}
          value={formatMoney(cost)}
        />
      ))}
      {top.length > 3 ? (
        <Line
          name={`${top.length - 3} more`}
          value={formatMoney(
            top.slice(3).reduce((sum, [, cost]) => sum + cost, 0),
          )}
        />
      ) : null}
      <div className="mt-2 border-t border-border pt-2">
        <Line name="So far" value={formatMoney(total)} />
        {before ? (
          <Line name={capital(before.name)} value={formatMoney(before.total)} />
        ) : null}
      </div>
    </Card>
  )
}

/** One session of a bar, or the small ones together, and where pressing it leads. */
function SessionReading({
  block: { rows, cost },
  ledger,
  isDaily,
  x,
  width,
}: {
  block: Block
  ledger: Ledger
  isDaily: boolean
  x: number
  width: number
}) {
  const [row] = rows
  if (rows.length > 1) {
    return (
      <Card x={x} width={width}>
        <Line
          name={`${rows.length} smaller sessions`}
          value={formatMoney(cost)}
          isStrong
        />
        <Leads>
          {isDaily ? "Click to see the day" : "Click to see the hour"}
        </Leads>
      </Card>
    )
  }
  const [title, more] = nameOf(row, ledger)
  return (
    <Card x={x} width={width}>
      <Line name={title} value={formatMoney(cost)} isStrong />
      {more ? <span className="mb-1 block truncate">{more}</span> : null}
      {row.models.slice(0, 3).map((lane) => (
        <Line
          key={lane}
          name={ledger.models[lane]?.name ?? "Other"}
          swatch={fillOf(lane)}
          value={formatMoney(row.byModel.get(lane) ?? 0)}
        />
      ))}
      <Line name={clock(row.start)} value={clocked(row.end - row.start)} />
      <Leads>Click to open in Traces</Leads>
    </Card>
  )
}

const Leads = ({ children }: { children: ReactNode }) => (
  <div className="mt-2 border-t border-border pt-2 text-link">{children}</div>
)

function Card({
  x,
  width,
  children,
}: {
  x: number
  width: number
  children: ReactNode
}) {
  const isLeft = x + CARD + 16 > width
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute top-7 z-10 border border-border-strong bg-surface p-3 text-caption"
      style={{
        width: CARD,
        left: Math.max(0, isLeft ? x - CARD - 12 : x + 12),
      }}
    >
      {children}
    </div>
  )
}

function Line({
  name,
  value,
  swatch,
  isStrong,
}: {
  name: string
  value: string
  swatch?: string
  isStrong?: boolean
}) {
  return (
    <span
      className={`flex items-center gap-2 leading-5 ${isStrong ? "mb-1 text-foreground" : ""}`}
    >
      {swatch ? <span className={`size-2 shrink-0 ${swatch}`} /> : null}
      <span className="min-w-0 truncate">{name}</span>
      <span className="ml-auto shrink-0 font-mono text-foreground tabular-nums">
        {value}
      </span>
    </span>
  )
}
