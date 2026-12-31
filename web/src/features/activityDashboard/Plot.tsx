import type { KeyboardEvent, MouseEvent, ReactNode } from "react"
import { type Drawn, grown, risen, STUB } from "./arrival"
import { barOf } from "./paths"
import type { AxisTick } from "./period"

/** The bin every chart is pointed at, or -1. */
export interface Pointing {
  bin: number
  onPoint: (bin: number) => void
  /** Shows one bin alone, where a bin is a day. */
  onPick?: (bin: number) => void
}

/** The blocks a bar is made of, where one can be pointed at by itself. */
export interface Blocks {
  /** The one pointed at, or -1. */
  at: number
  /** How many a bin has. */
  count: (bin: number) => number
  /** The one at a height from the top of the chart, or -1. */
  under: (bin: number, y: number) => number
  onPoint: (block: number) => void
  onOpen: (bin: number, block: number) => void
}

/** A chart's room: what is pointed at along its width, and the words under it. */
export function Plot({
  label,
  said,
  width,
  height,
  bins,
  drawn,
  now,
  nowName,
  ticks,
  pointing,
  blocks,
  children,
  over,
}: {
  label: string
  /** What the bin pointed at says, for a reader who hears it. */
  said: string
  width: number
  height: number
  /** How many bins fill the width, and how many of them have begun. */
  bins: number
  drawn: number
  /** Where now is, in bins, and what it is called there, if there is room. */
  now: number
  nowName: string
  ticks: AxisTick[]
  pointing: Pointing
  blocks?: Blocks
  children: ReactNode
  /** Laid over the drawing. */
  over?: ReactNode
}) {
  const { bin, onPoint, onPick } = pointing
  const binUnder = (event: MouseEvent) => {
    const { left } = event.currentTarget.getBoundingClientRect()
    const under = Math.floor(((event.clientX - left) / width) * bins)
    return under >= 0 && under < drawn ? under : -1
  }
  const onLeave = () => {
    onPoint(-1)
    blocks?.onPoint(-1)
  }
  const onKeyDown = (event: KeyboardEvent) => {
    // Browser shortcuts: Alt or Cmd with Left goes back, Ctrl with Home scrolls up.
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const from = bin < 0 ? drawn : bin
    const next = {
      ArrowLeft: Math.max(0, from - 1),
      ArrowRight: Math.min(drawn - 1, from + 1),
      Home: 0,
      End: drawn - 1,
    }[event.key]
    const isUp = event.key === "ArrowUp"
    if (next !== undefined) {
      onPoint(next)
      blocks?.onPoint(-1)
    } else if (blocks && bin >= 0 && (isUp || event.key === "ArrowDown")) {
      const to = blocks.at + (isUp ? 1 : -1)
      blocks.onPoint(Math.max(-1, Math.min(blocks.count(bin) - 1, to)))
    } else if (event.key === "Enter" && bin >= 0) {
      // Fewer blocks can have been drawn since one was pointed at.
      const isOnBlock =
        blocks && blocks.at >= 0 && blocks.at < blocks.count(bin)
      if (isOnBlock) blocks.onOpen(bin, blocks.at)
      else onPick?.(bin)
    } else return
    event.preventDefault()
  }
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={1}
      aria-valuemax={drawn}
      aria-valuenow={(bin < 0 ? drawn - 1 : bin) + 1}
      aria-valuetext={said}
      className={`relative touch-pan-y focus-visible:otari-focus-ring ${bin >= 0 && onPick ? "cursor-pointer" : ""}`}
      style={{ height: height + 28 }}
      onPointerMove={(event) => {
        const under = binUnder(event)
        onPoint(under)
        if (!blocks) return
        // A finger is too wide for one block, so it picks the day.
        const isFine = under >= 0 && event.pointerType !== "touch"
        const { top } = event.currentTarget.getBoundingClientRect()
        blocks.onPoint(isFine ? blocks.under(under, event.clientY - top) : -1)
      }}
      onPointerLeave={onLeave}
      onBlur={(event) => {
        // Pressing a block moves the focus to it.
        if (!event.currentTarget.contains(event.relatedTarget)) onLeave()
      }}
      onKeyDown={onKeyDown}
      onClick={(event) => {
        const under = binUnder(event)
        if (under < 0) return
        // A quick press lands before the link over the block is there to take it.
        const { pointerType } = event.nativeEvent as PointerEvent
        const { top } = event.currentTarget.getBoundingClientRect()
        const block =
          blocks && pointerType === "mouse"
            ? blocks.under(under, event.clientY - top)
            : -1
        if (blocks && block >= 0) blocks.onOpen(under, block)
        else onPick?.(under)
      }}
    >
      <Stage {...{ width, height, bins, now, nowName, ticks }}>
        {children}
      </Stage>
      {over}
    </div>
  )
}

/** The foot of a chart and the words under it, which are known before anything else. */
export function Stage({
  width,
  height,
  bins,
  now,
  nowName,
  ticks,
  children,
}: {
  width: number
  height: number
  bins: number
  now: number
  nowName: string
  ticks: AxisTick[]
  children: ReactNode
}) {
  if (!width) return null
  return (
    <>
      <svg
        aria-hidden
        height={height + 12}
        className="absolute inset-x-0 top-0 w-full overflow-visible"
      >
        {children}
        <path
          d={`M0 ${height + 0.5}H${width}`}
          className="stroke-border-strong"
        />
        <path
          d={ticks
            .map(({ place }) => {
              const x = Math.min(Math.round((place / bins) * width), width - 1)
              return `M${x + 0.5} ${height + 1}v5`
            })
            .join("")}
          className="stroke-control-border opacity-50"
        />
        <Diamond x={(now / bins) * width} y={height + 6} />
      </svg>
      <Axis {...{ ticks, width, height, bins, now, nowName }} />
    </>
  )
}

const Diamond = ({ x, y }: { x: number; y: number }) => (
  <path
    d={`M${x} ${y - 4}L${x + 4} ${y}L${x} ${y + 4}L${x - 4} ${y}z`}
    className="fill-muted"
  />
)

/** Under its place, or as near as it gets while staying inside the chart. */
const held = (share: number) => ({
  transform: `translateX(clamp(0px, ${share * 100}cqw - 50%, 100cqw - 100%))`,
})

/** A letter of the axis, in pixels, and what keeps two words apart. */
const LETTER = 6.6
const APART = 12

/** Where a word stands on the axis, as `held` leaves it. */
function standing(word: string, at: number, width: number) {
  const long = word.length * LETTER
  const from = Math.max(0, Math.min(at - long / 2, width - long))
  return { from, to: from + long }
}

/** The ticks that are clear of the name of now. */
export function clearOf(
  nowName: string,
  now: number,
  ticks: AxisTick[],
  bins: number,
  width: number,
): AxisTick[] {
  if (!nowName) return ticks
  const at = (place: number) => (place / bins) * width
  const name = standing(nowName, at(now), width)
  return ticks.filter(({ place, label }) => {
    const { from, to } = standing(label, at(place), width)
    return to + APART <= name.from || from >= name.to + APART
  })
}

function Axis({
  ticks,
  width,
  height,
  bins,
  now,
  nowName,
}: {
  ticks: AxisTick[]
  width: number
  height: number
  bins: number
  now: number
  nowName: string
}) {
  const word =
    "absolute top-0 left-0 text-mono-micro leading-[14px] whitespace-nowrap"
  return (
    <span
      aria-hidden
      className="@container absolute inset-x-0 h-3.5"
      style={{ top: height + 14 }}
    >
      {clearOf(nowName, now, ticks, bins, width).map(
        ({ place, label, isLate }) => (
          <span
            key={place}
            className={`${word} text-subtle ${isLate ? "transition-opacity duration-300 ease-out motion-reduce:transition-none starting:opacity-0" : ""}`}
            style={held(place / bins)}
          >
            {label}
          </span>
        ),
      )}
      <span className={`${word} text-foreground`} style={held(now / bins)}>
        {nowName}
      </span>
    </span>
  )
}

export function GridLines({
  lines,
  y,
  width,
}: {
  lines: number[]
  y: (value: number) => number
  width: number
}) {
  return (
    <path
      d={lines.map((one) => `M0 ${Math.round(y(one)) + 0.5}H${width}`).join("")}
      className="stroke-border-subtle"
    />
  )
}

export function GridWords({
  lines,
  y,
  say,
}: {
  lines: number[]
  y: (value: number) => number
  say: (value: number) => string
}) {
  return lines.map((one) => (
    <text
      key={one}
      x={0}
      y={Math.round(y(one)) - 5}
      className="text-mono-micro fill-(--color-text-subtle)"
    >
      {say(one)}
    </text>
  ))
}

/** A point on a line, with the ground showing around it. */
export function Dot({
  x,
  y,
  radius,
  className,
}: {
  x: number
  y: number
  radius: number
  className: string
}) {
  return (
    <>
      <circle cx={x} cy={y} r={radius + 2} className="fill-background" />
      <circle cx={x} cy={y} r={radius} className={className} />
    </>
  )
}

/** What of a chart is drawn so far, uncovered from its left. */
export function Uncovered({
  id,
  drawn,
  from = 0,
  to,
  children,
}: {
  id: string
  /** Of the way between the two, or 1 for all of it. */
  drawn: number
  from?: number
  to: number
  children: ReactNode
}) {
  if (drawn === 1) return children
  const start = from || -4
  return (
    <>
      <clipPath id={id} data-uncovers>
        <rect
          x={start}
          y={-20}
          width={Math.max(0, from + (to - from) * drawn - start)}
          height={2000}
        />
      </clipPath>
      <g clipPath={`url(#${id})`}>{children}</g>
    </>
  )
}

/** The days that have been, before what each came to is known. */
export function Stubs({
  bars,
  x,
  bar,
  foot,
  drawn,
}: {
  bars: number
  /** The middle of each. */
  x: (bar: number) => number
  bar: number
  foot: number
  /** Leaves out those that have been reached. */
  drawn?: Drawn
}) {
  if (drawn?.isWhole) return null
  return (
    <path
      d={Array.from({ length: bars }, (_, i) =>
        drawn && risen(drawn, i, bars) ? "" : barOf(x(i), bar, foot, STUB),
      ).join("")}
      className={`fill-muted ${drawn ? "opacity-30" : "opacity-85"}`}
    />
  )
}

/** Bars from the foot up, each as far as it has risen. */
export const barsOf = (
  heights: number[],
  x: (bar: number) => number,
  bar: number,
  foot: number,
  drawn: Drawn,
) =>
  heights
    .map((height, i) =>
      barOf(x(i), bar, foot, grown(height, risen(drawn, i, heights.length))),
    )
    .join("")

/** Light going along the days while they are counted. */
export const Waiting = ({ foot, to }: { foot: number; to: number }) => (
  <span
    className="absolute left-0 overflow-hidden"
    style={{ top: foot - STUB, height: STUB, width: to }}
  >
    <span className="activity-counting block h-full" />
  </span>
)
