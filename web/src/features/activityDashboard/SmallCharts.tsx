import { useId } from "react"
import {
  formatCount,
  formatPct,
  formatTokensCompact,
} from "@/shared/helpers/format"
import { useDrawn } from "./arrival"
import { Figure } from "./Figure"
import { allTokens, type Bin, newTokens, type Slowest } from "./ledger"
import {
  barsOf,
  Dot,
  GridLines,
  GridWords,
  Plot,
  type Pointing,
  Stage,
  Stubs,
  Uncovered,
  Waiting,
} from "./Plot"
import {
  barOf,
  barWidth,
  clockUnder,
  heightAt,
  type Point,
  roundOver,
  smooth,
} from "./paths"
import { axisOf, binName, type Period, placeOf } from "./period"
import { useSize } from "./useSize"
import { clocked, clockedParts, clockedRound } from "./words"

const HEIGHT = 88
/** How near the day pointed at comes to another word before that one makes way. */
const NEAR = 110

export interface SmallProps {
  period: Period
  bins: Bin[]
  /** The whole stretch. */
  whole: Bin
  now: number
  pointing: Pointing
}

/** The bin pointed at, or the whole stretch where none is. */
const readingOf = ({ bins, whole, pointing }: SmallProps) =>
  bins[pointing.bin] ?? whole

const SECTION =
  "min-w-0 px-(--pad) pt-5 pb-4 @min-[60rem]:not-first:pl-(--in) @min-[60rem]:not-last:pr-(--in)"
/** A bar of a week. The first days of a month are no wider. */
const WIDEST = 48
const FIGURES = "mb-6 grid grid-cols-3 gap-4"

/** What the three of them share: the room, the axis and the bin pointed at. */
function useSmall({
  period,
  bins,
  now,
  pointing,
}: Omit<SmallProps, "whole" | "bins"> & { bins: { length: number } }) {
  const [{ width }, ref] = useSize()
  const count = period.edges.length - 1
  // They stop at now, which is what they are measured up to.
  const ends = Math.max(1, bins.length)
  const x = (bin: number) => ((bin + 0.5) / ends) * width
  const bar = Math.min(WIDEST, barWidth(width, ends))
  const name = pointing.bin >= 0 ? binName(period, pointing.bin) : ""
  const shown = { ...period, edges: period.edges.slice(0, ends + 1) }
  const place =
    count === ends ? Math.min(ends, placeOf(period.edges, now)) : ends - 0.5
  // The last one goes by "Today", which is there already.
  const isNamed = name !== "" && pointing.bin < ends - 1
  const named = x(pointing.bin)
  const ticks = axisOf(shown, width).slice(0, isNamed && named < NEAR ? 0 : 1)
  if (isNamed) ticks.push({ place: pointing.bin + 0.5, label: name })
  const isNowHidden = isNamed && (place / ends) * width - named < NEAR
  return {
    ref,
    x,
    bar,
    name,
    width,
    column:
      pointing.bin >= 0 ? (
        <rect
          x={x(pointing.bin) - width / ends / 2}
          width={width / ends}
          height={HEIGHT}
          className="fill-surface-subtle"
        />
      ) : null,
    plot: {
      width,
      height: HEIGHT,
      bins: ends,
      drawn: bins.length,
      now: place,
      nowName: isNowHidden ? "" : period.id === "today" ? "Now" : "Today",
      ticks,
      pointing,
    },
  }
}

const NOTHING: Pointing = { bin: -1, onPoint: () => {} }

function SmallLoading({
  names,
  ...props
}: {
  names: [name: string, swatch?: string][]
  period: Period
  now: number
  bars: number
}) {
  const { ref, x, bar, plot } = useSmall({
    ...props,
    bins: { length: props.bars },
    pointing: NOTHING,
  })
  return (
    <section className={SECTION}>
      <div className={FIGURES}>
        {names.map(([name, swatch]) => (
          <Figure key={name} name={name} swatch={swatch} value={null} />
        ))}
      </div>
      <div ref={ref} className="relative" style={{ height: HEIGHT + 28 }}>
        <Stage {...plot}>
          <Stubs bars={props.bars} x={x} bar={bar} foot={HEIGHT} />
        </Stage>
        <Waiting foot={HEIGHT} to={plot.width} />
      </div>
    </section>
  )
}

/** The three of them, before anything is known but their names and days. */
export function SmallChartsLoading({
  before,
  ...props
}: {
  period: Period
  now: number
  bars: number
  /** What the stretch before is called, where there is one. */
  before: string | undefined
}) {
  return (
    <>
      <SmallLoading
        {...props}
        names={[
          ["Tokens"],
          ["From cache", "bg-chart-cat-1"],
          ["New", "bg-foreground"],
        ]}
      />
      <SmallLoading
        {...props}
        names={[
          ["Model time"],
          ["Most calls", "bg-chart-cat-1"],
          ["Slowest 10%", "bg-chart-cat-other"],
        ]}
      />
      <SmallLoading
        {...props}
        names={[["Failed calls", "bg-danger"], ["Out of"], [before ?? "Share"]]}
      />
    </>
  )
}

export function TokensChart(props: SmallProps) {
  const { bins } = props
  const { ref, x, bar, name, width, column, plot } = useSmall(props)
  const read = readingOf(props)
  const over = roundOver(Math.max(1, ...bins.map(allTokens)))
  const most = over * 1.12
  const y = (value: number) => HEIGHT - (value / most) * HEIGHT
  // An axis for nothing would only be made up.
  const grid = props.whole.calls ? [over] : []
  const drawn = useDrawn()
  const tall = (value: number) => HEIGHT - y(value)
  // New stands on what came from the cache, so both rise as one bar.
  const whole = barsOf(
    bins.map((one) => tall(allTokens(one))),
    x,
    bar,
    HEIGHT,
    drawn,
  )
  const cached = barsOf(
    bins.map((one) => tall(one.cached)),
    x,
    bar,
    HEIGHT,
    drawn,
  )
  return (
    <section className={SECTION} aria-label="Tokens">
      <div className={FIGURES}>
        <Figure name="Tokens" value={formatTokensCompact(allTokens(read))} />
        <Figure
          name="From cache"
          swatch="bg-chart-cat-1"
          value={formatTokensCompact(read.cached)}
        />
        <Figure
          name="New"
          swatch="bg-foreground"
          value={formatTokensCompact(newTokens(read))}
        />
      </div>
      <div ref={ref}>
        <Plot
          label="Tokens"
          said={`${name} ${formatTokensCompact(allTokens(read))} tokens`}
          {...plot}
        >
          {column}
          <g data-arrives>
            <GridLines lines={grid} y={y} width={width} />
          </g>
          <Stubs bars={bins.length} {...{ x, bar, drawn }} foot={HEIGHT} />
          <g className="opacity-80">
            <path d={whole} className="fill-foreground" />
            <path d={cached} className="fill-chart-cat-1" />
          </g>
          <g data-arrives>
            <GridWords lines={grid} y={y} say={formatTokensCompact} />
          </g>
        </Plot>
      </div>
    </section>
  )
}

export function TimeChart({
  slowest,
  ...props
}: SmallProps & { slowest: Slowest }) {
  const { bins } = props
  const id = useId()
  const { ref, x, bar, name, width, column, plot } = useSmall(props)
  const read = readingOf(props)
  const slow = slowest.bins[props.pointing.bin] ?? slowest.whole
  const parts = clockedParts(read.time, slow)
  const most = Math.max(1000, ...bins.map((one) => one.time)) * 1.12
  const y = (value: number) => HEIGHT - (value / most) * HEIGHT
  const grid = props.whole.calls ? [clockUnder(most)] : []
  // Broken where nothing ran.
  const runs = bins.reduce<Point[][]>(
    (all, one, i) => {
      if (one.calls)
        all[all.length - 1].push([x(i), y(one.time - slowest.bins[i])])
      else all.push([])
      return all
    },
    [[]],
  )
  const last = runs[runs.length - 1].at(-1)
  const drawn = useDrawn()
  const known = runs.flat()
  const tip = last ? Math.min(last[0], width * drawn.front) : 0
  return (
    <section className={SECTION} aria-label="Model time">
      <div className={FIGURES}>
        <Figure name="Model time" value={clocked(read.time)} />
        <Figure
          name="Most calls"
          swatch="bg-chart-cat-1"
          value={read.time > slow ? parts.rest : "None"}
        />
        <Figure
          name="Slowest 10%"
          swatch="bg-chart-cat-other"
          value={slow ? parts.part : "None"}
        />
      </div>
      <div ref={ref}>
        <Plot
          label="Model time"
          said={`${name} ${clocked(read.time)}, ${slow ? parts.part : "none"} of it the slowest calls`}
          {...plot}
        >
          <defs>
            <linearGradient id={id} x1={0} x2={0} y1={0} y2={1}>
              <stop
                className="[stop-color:var(--color-chart-cat-1)]"
                stopOpacity={0.34}
              />
              <stop
                offset={1}
                className="[stop-color:var(--color-chart-cat-1)]"
                stopOpacity={0}
              />
            </linearGradient>
          </defs>
          {column}
          <g data-arrives>
            <GridLines lines={grid} y={y} width={width} />
          </g>
          <Stubs bars={bins.length} {...{ x, bar, drawn }} foot={HEIGHT} />
          <Uncovered id={`${id}line`} drawn={drawn.front} to={width}>
            <path
              d={bins
                .map(({ time }, i) => {
                  const slow = slowest.bins[i]
                  return slow
                    ? barOf(
                        x(i),
                        Math.min(2, bar),
                        y(time - slow),
                        y(time - slow) - y(time),
                      )
                    : ""
                })
                .join("")}
              className="fill-chart-cat-other opacity-60"
            />
            {runs
              .filter((run) => run.length > 1)
              .map((run) => (
                <g key={run[0][0]}>
                  <path
                    d={`${smooth(run)}V${HEIGHT}H${run[0][0]}z`}
                    fill={`url(#${id})`}
                  />
                  <path
                    d={smooth(run)}
                    fill="none"
                    strokeWidth={1.5}
                    className="stroke-chart-cat-1"
                  />
                </g>
              ))}
          </Uncovered>
          {/* A day between two of nothing has no line to be on. */}
          {runs
            .filter((run) => run.length === 1 && run[0] !== last)
            .map(([[at, height]]) => (
              <circle
                key={at}
                cx={at}
                cy={height}
                r={1.5}
                className={`fill-chart-cat-1 ${at > width * drawn.front ? "opacity-0" : ""}`}
              />
            ))}
          {last ? (
            <Dot
              x={tip}
              y={heightAt(known, tip)}
              radius={2.5}
              className="fill-chart-cat-1"
            />
          ) : null}
          <g data-arrives>
            <GridWords lines={grid} y={y} say={clockedRound} />
          </g>
        </Plot>
      </div>
    </section>
  )
}

export function FailedChart({
  before,
  ...props
}: SmallProps & {
  /** The stretch before, to the same moment. */
  before: { name: string; failed: number } | null
}) {
  const { bins, whole } = props
  const id = useId()
  const { ref, x, bar, name, width, column, plot } = useSmall(props)
  const read = readingOf(props)
  const over = roundOver(Math.max(4, whole.failed))
  const most = over * 1.12
  const y = (value: number) => HEIGHT - (value / most) * HEIGHT
  const grid = whole.failed ? [over] : []
  let sum = 0
  const curve: Point[] = [
    [0, HEIGHT],
    ...bins.map((one, i): Point => {
      sum += one.failed
      return [x(i), y(sum)]
    }),
  ]
  const drawn = useDrawn()
  const tip = Math.min(x(bins.length - 1), width * drawn.front)
  return (
    <section className={SECTION} aria-label="Failed calls">
      <div className={FIGURES}>
        <Figure
          name="Failed calls"
          swatch="bg-danger"
          value={formatCount(read.failed)}
        />
        <Figure name="Out of" value={formatCount(read.calls)} />
        {before && !name ? (
          <Figure name={before.name} value={formatCount(before.failed)} />
        ) : (
          <Figure
            name="Share"
            value={read.calls ? formatPct(read.failed / read.calls) : "None"}
          />
        )}
      </div>
      <div ref={ref}>
        <Plot
          label="Failed calls"
          said={`${name} ${read.failed} of ${read.calls} failed`}
          {...plot}
        >
          <defs>
            <linearGradient id={id} x1={0} x2={0} y1={0} y2={1}>
              <stop
                className="[stop-color:var(--color-danger)]"
                stopOpacity={0.24}
              />
              <stop
                offset={1}
                className="[stop-color:var(--color-danger)]"
                stopOpacity={0}
              />
            </linearGradient>
          </defs>
          {column}
          <g data-arrives>
            <GridLines lines={grid} y={y} width={width} />
          </g>
          <Stubs bars={bins.length} {...{ x, bar, drawn }} foot={HEIGHT} />
          {whole.failed ? (
            <Uncovered id={`${id}line`} drawn={drawn.front} to={width}>
              <path d={`${smooth(curve)}V${HEIGHT}H0z`} fill={`url(#${id})`} />
              <path
                d={smooth(curve)}
                fill="none"
                strokeWidth={1.5}
                className="stroke-danger"
              />
            </Uncovered>
          ) : null}
          <path
            d={barsOf(
              bins.map((one) => HEIGHT - y(one.failed)),
              x,
              bar,
              HEIGHT,
              drawn,
            )}
            className="fill-danger opacity-80"
          />
          {whole.failed ? (
            <Dot
              x={tip}
              y={heightAt(curve, tip)}
              radius={2.5}
              className="fill-danger"
            />
          ) : null}
          <g data-arrives>
            <GridWords lines={grid} y={y} say={formatCount} />
          </g>
        </Plot>
      </div>
    </section>
  )
}
