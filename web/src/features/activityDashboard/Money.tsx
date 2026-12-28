import { SeverityMark } from "@/design-system/metrics/SeverityMark"
import type { HomeAccountTile } from "@/features/home/overlayHomeAccount"
import { formatUsd, formatUsdHeadline } from "@/shared/helpers/format"
import { Climbing } from "./Climbing"
import { Blank, Figure } from "./Figure"
import type { Bin } from "./ledger"
import { binName, type Period, placeOf, timeAt } from "./period"
import type { Curve } from "./SpendChart"
import { clock, dayMonth } from "./time"
import type { OwnLimit } from "./useOwnLimit"
import { capital } from "./words"

const ordinal = (day: number) => {
  const rule = new Intl.PluralRules("en-US", { type: "ordinal" }).select(day)
  const ends: Partial<Record<Intl.LDMLPluralRule, string>> = {
    one: "st",
    two: "nd",
    few: "rd",
  }
  return `${day}${ends[rule] ?? "th"}`
}

const LINK =
  "relative text-foreground underline decoration-border-strong underline-offset-4 hover:decoration-current focus-visible:otari-focus-ring pointer-coarse:before:absolute pointer-coarse:before:-inset-y-3 pointer-coarse:before:inset-x-0"

const FIGURES =
  "mb-3 grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-x-4 gap-y-4"

const Dashes = () => (
  <svg aria-hidden width={12} height={2} className="shrink-0">
    <path
      d="M0 1H12"
      strokeWidth={2}
      strokeDasharray="2 3"
      className="stroke-chart-cat-1"
    />
  </svg>
)

const Hatch = () => (
  <svg aria-hidden width={8} height={8} className="shrink-0">
    <path d="M0 4L4 0M0 8L8 0M4 8L8 4" className="stroke-attention" />
  </svg>
)

/** As far into the month before, or all of it where that is a shorter one. */
const inMonthBefore = (previous: number[], place: number) =>
  Math.min(timeAt(previous, place), previous[previous.length - 1] - 1)

const beforeName = ({ id, edges, previous, before }: Period, now: number) => {
  const by = () => {
    if (id === "today") return clock(now)
    if (id !== "month" || !previous) return "now"
    const then = inMonthBefore(previous, placeOf(edges, now))
    return `the ${ordinal(new Date(then).getDate())}`
  }
  return `${capital(before)} by ${by()}`
}

/** The stretch before to the same moment, where there is little room. */
export const previousName = (
  { id, previous, before }: Period,
  place: number,
) =>
  id === "month" && previous
    ? `By ${dayMonth(inMonthBefore(previous, place))}`
    : capital(before)

const hasAhead = ({ id }: Period) => id === "month" || id === "today"

const AccountFigure = ({
  tile,
  isBlank,
}: {
  tile: HomeAccountTile
  isBlank?: boolean
}) => (
  <Figure
    isLarge
    name={tile.label}
    mark={tile.runsOutAt ? <Hatch /> : undefined}
    value={isBlank ? null : tile.value}
    note={
      isBlank ? (
        BLANK_NOTE
      ) : (
        <>
          {tile.severity ? <SeverityMark severity={tile.severity} /> : null}
          <span>{tile.subline}</span>
          {tile.graphic}
        </>
      )
    }
  />
)

const BLANK_NOTE = (
  <span>
    <Blank className="w-28 opacity-60" />
  </span>
)

/** The same figures under the same names, before any of them is known. */
export function MoneyLoading({
  period,
  now,
  tiles,
}: {
  period: Period
  now: number
  tiles: readonly HomeAccountTile[]
}) {
  const blank = { isLarge: true, value: null, note: BLANK_NOTE }
  return (
    <div className={FIGURES}>
      <Figure {...blank} name={period.name} swatch="bg-chart-cat-1" />
      {period.previous ? (
        <Figure
          {...blank}
          name={beforeName(period, now)}
          swatch="bg-chart-cat-other"
        />
      ) : (
        <Figure {...blank} name={busiestName(period)} />
      )}
      {hasAhead(period) ? (
        <Figure {...blank} name="Heading for" mark={<Dashes />} />
      ) : (
        <Figure {...blank} name="A day" />
      )}
      {tiles.map((tile) => (
        <AccountFigure key={tile.label} tile={tile} isBlank />
      ))}
    </div>
  )
}

const busiestName = ({ id }: Period) =>
  id === "today" ? "Busiest hour" : "Busiest day"

/** Under this many times as much, how many times says more than how much. */
const TIMES = 10

function comparison(spent: number, byNow: number, { id, before }: Period) {
  if (!byNow) return null
  const change = spent / byNow - 1
  if (Math.abs(change) < 0.005) return "The same"
  if (change >= TIMES - 1) return `${formatUsdHeadline(spent - byNow)} more`
  const share = `${Math.round(Math.abs(change) * 100)}%`
  if (id === "7d") return `${share} ${change > 0 ? "more" : "less"}`
  return change >= 2
    ? `${(change + 1).toFixed(1)} times ${before}`
    : `${share} ${change > 0 ? "ahead of" : "behind"} ${before}`
}

/** The figures over the chart, each under the line it is drawn as. */
export function Money({
  period,
  now,
  spent,
  curve,
  before,
  heading,
  busiest,
  bins,
  days,
  tiles,
  limit,
}: {
  period: Period
  now: number
  spent: number
  /** The way it got there. */
  curve: Curve
  before: { byNow: number; all: number } | null
  /** What the stretch is on its way to. */
  heading: number | undefined
  busiest: number
  bins: Bin[]
  /** Days of the stretch since the first call of all. */
  days: number
  /** The organization's money, where this build holds any. */
  tiles: readonly HomeAccountTile[]
  limit?: OwnLimit
}) {
  const limitWords = (
    <>
      {limit?.onEdit ? (
        <button type="button" onClick={limit.onEdit} className={LINK}>
          {limit.label ? `Limit ${limit.label}` : "Set a limit"}
        </button>
      ) : limit?.label ? (
        <span>Limit {limit.label}</span>
      ) : null}
      {limit?.nearer ? <span>Limit {limit.nearer}</span> : null}
    </>
  )
  return (
    <div className={FIGURES}>
      <Figure
        isLarge
        name={period.name}
        swatch="bg-chart-cat-1"
        value={<Climbing curve={curve} />}
        note={before ? comparison(spent, before.byNow, period) : null}
      />
      {before ? (
        <Figure
          isLarge
          name={beforeName(period, now)}
          swatch="bg-chart-cat-other"
          value={formatUsd(before.byNow)}
          note={`${formatUsd(before.all)} in all`}
        />
      ) : (
        <Figure
          isLarge
          name={busiestName(period)}
          value={formatUsd(bins[busiest]?.cost ?? 0)}
          note={spent > 0 ? binName(period, busiest) : null}
        />
      )}
      {heading === undefined ? (
        <Figure
          isLarge
          name="A day"
          value={formatUsd(spent / days)}
          note={<>on average {limitWords}</>}
        />
      ) : (
        <Figure
          isLarge
          name="Heading for"
          mark={<Dashes />}
          value={formatUsdHeadline(heading)}
          note={
            <>
              {period.id === "today"
                ? "by midnight"
                : `by ${dayMonth(timeAt(period.edges, period.edges.length - 1.5))}`}{" "}
              {limitWords}
            </>
          }
        />
      )}
      {tiles.map((tile) => (
        <AccountFigure key={tile.label} tile={tile} />
      ))}
    </div>
  )
}
