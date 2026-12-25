import { use, useState } from "react"
import {
  type HomeAccountTile,
  useHomeAccount,
} from "@/features/home/overlayHomeAccount"
import { HarnessMark } from "@/shared/components/marks/BrandMark"
import { ArrivalContext } from "./arrival"
import { Bands } from "./Bands"
import { BreakdownLoading, COMPARE } from "./Breakdown"
import { chipsOf, Header } from "./Header"
import { lastHeld, lastRows, type Rows } from "./lastVisit"
import { MoneyLoading, previousName } from "./Money"
import { Stage, Stubs, Waiting } from "./Plot"
import { pileWidth } from "./paths"
import { axisOf, type Period, periodOf, placeOf } from "./period"
import { SessionListLoading } from "./SessionList"
import { SmallChartsLoading } from "./SmallCharts"
import { LEAST, UNDER } from "./SpendChart"
import { DAY } from "./time"
import { useSize } from "./useSize"
import { useView } from "./useView"

/**
 * The page with all that is known before its record is: the dates, the names and
 * the days so far. Everything already stands where it will be.
 */
export function DashboardLoading() {
  const held = lastHeld()
  const [view, go] = useView(held)
  const { tiles } = useHomeAccount()
  const now = Date.now()
  const period = periodOf(view.period, now, now - held * DAY)
  return (
    <div className="otari-bleed @container -mt-(--air) [--pad:var(--gutter)]">
      <h1 className="text-title sr-only">Activity</h1>
      <Header
        {...{ view, go, period, held, now }}
        chips={chipsOf(view, period, go)}
      >
        <span role="status" className="otari-late">
          Loading your calls
        </span>
      </Header>
      <div aria-hidden data-waits key={view.period}>
        <StandIns {...{ period, now, tiles }} rows={lastRows(view.period)} />
        {/* Any one brings the drawings of them all, so they come up with the names. */}
        <span className="hidden">
          <HarnessMark harness="codex" step={14} />
        </span>
      </div>
    </div>
  )
}

interface StandInProps {
  period: Period
  now: number
  tiles: readonly HomeAccountTile[]
  rows: [models: Rows, agents: Rows]
}

function StandIns({
  period,
  now,
  tiles,
  rows: [models, agents],
}: StandInProps) {
  const bars = period.edges.findIndex((edge) => edge > now)
  return (
    <>
      <Bands
        main={
          <>
            <MoneyLoading {...{ period, now, tiles }} />
            <SpendLoading {...{ period, now, bars }} />
          </>
        }
        beside={
          <>
            <BreakdownLoading title="Models" {...models} />
            <BreakdownLoading title="Agents" {...agents} />
            <span className={COMPARE}>Compare model costs</span>
          </>
        }
        small={
          <SmallChartsLoading
            {...{ period, now, bars }}
            before={
              period.previous
                ? previousName(period, placeOf(period.edges, now))
                : undefined
            }
          />
        }
      />
      <SessionListLoading />
    </>
  )
}

/** The stand-ins once more, going as what they stood in for comes up under them. */
export function StandInsLeaving(props: StandInProps) {
  const arrival = use(ArrivalContext)
  const [isLeaving, setIsLeaving] = useState(() => arrival?.wasSeen() ?? false)
  if (!isLeaving) return null
  return (
    <div
      aria-hidden
      data-leaves
      className="pointer-events-none absolute inset-0 -z-10 overflow-hidden"
      onAnimationEnd={() => setIsLeaving(false)}
    >
      <StandIns {...props} />
    </div>
  )
}

function SpendLoading({
  period,
  now,
  bars,
}: {
  period: Period
  now: number
  bars: number
}) {
  const [{ width, height: room }, ref] = useSize()
  const height = Math.max(LEAST, room - UNDER)
  const count = period.edges.length - 1
  return (
    <div ref={ref} className="relative min-h-[316px] flex-1">
      <div className="absolute inset-0">
        <Stage
          {...{ width, height }}
          bins={count}
          now={placeOf(period.edges, now)}
          nowName={period.id === "today" ? "Now" : "Today"}
          ticks={axisOf(period, width)}
        >
          <Stubs
            bars={bars}
            x={(i) => ((i + 0.5) / count) * width}
            bar={pileWidth(width, count)}
            foot={height}
          />
        </Stage>
        <Waiting foot={height} to={(bars / count) * width} />
      </div>
    </div>
  )
}
