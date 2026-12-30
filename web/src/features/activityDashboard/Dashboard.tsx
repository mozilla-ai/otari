import { Link } from "@tanstack/react-router"
import { type ReactNode, useEffect, useEffectEvent, useState } from "react"
import type { TraceActivity } from "@/client"
import { useHomeAccount } from "@/features/home/overlayHomeAccount"
import { HarnessMark } from "@/shared/components/marks/BrandMark"
import { formatCount } from "@/shared/helpers/format"
import { type Arrival, ArrivalContext } from "./arrival"
import { PADS } from "./Bands"
import { Breakdown, COMPARE } from "./Breakdown"
import { Charts } from "./Charts"
import { colored } from "./colors"
import { StandInsLeaving } from "./DashboardLoading"
import { chipsOf, Header } from "./Header"
import { keyOf } from "./lanes"
import { MOST, type Rows, rowsOf, useRemember } from "./lastVisit"
import {
  aheadOf,
  binOf,
  binsOf,
  curveOf,
  ledgerOf,
  type Picks,
  picked,
  runningOf,
  sharesOf,
  slowestOf,
  spentIn,
  whenSpent,
} from "./ledger"
import { Money, previousName } from "./Money"
import { daysHeld, periodOf, placeOf, timeAt } from "./period"
import { SessionList } from "./SessionList"
import type { Curve, Stop } from "./SpendChart"
import { type SessionDay, sessionBins, sessionDays } from "./sessions"
import { DAY, HOUR, startOfDay } from "./time"
import { useArriving } from "./useArriving"
import type { OwnLimit } from "./useOwnLimit"
import { useView, type View } from "./useView"
import { counted } from "./words"

/** How far ahead the money is followed, to say when it stops. */
const OUTLOOK = 45 * DAY

export function Dashboard({
  activity,
  limit,
  notice,
  arrival,
}: {
  activity: TraceActivity
  limit?: OwnLimit
  notice?: ReactNode
  /** Set where somebody has been waiting for the page. */
  arrival: Arrival | null
}) {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 30_000)
    return () => clearInterval(timer)
  }, [])
  const [page, settle] = useArriving(arrival)
  const held = daysHeld(activity.start, now)
  const [view, show] = useView(held)
  const tiles = useHomeAccount().tiles.slice(0, 2)
  const go = (next: Partial<View>) => {
    settle()
    show(next)
  }

  const ledger = colored(ledgerOf(activity), view.period, startOfDay(now))
  const { models, agents } = ledger
  const picks: Picks = {
    model: models.findIndex((lane) => keyOf(lane) === view.model),
    agent: agents.findIndex((lane) => keyOf(lane) === view.agent),
  }
  const isFiltered = picks.model >= 0 || picks.agent >= 0
  const everything = picked(ledger, { model: -1, agent: -1 })
  const whole = runningOf(ledger, everything)
  const rows = isFiltered ? picked(ledger, picks) : everything
  // Each list keeps the choices beside the one made in it.
  const besideModel = picked(ledger, { ...picks, model: -1 })
  const besideAgent = picked(ledger, { ...picks, agent: -1 })
  const run = isFiltered ? runningOf(ledger, rows) : whole

  const period = periodOf(view.period, now, activity.start)
  const { edges, previous } = period
  const start = edges[0]
  const end = edges[edges.length - 1]
  const place = placeOf(edges, now)
  const bins = binsOf(ledger, rows, run, period, now)
  const sessionsOf = sessionBins(ledger, rows, edges, now)
  const total = binOf(ledger, rows, run.at, start, now + 1)
  const isDaily = view.period !== "today"

  const perBin = view.period === "7d" ? 6 : 1
  const curve: Curve = [
    ...curveOf(run, edges, now, perBin),
    [place, total.cost],
  ]
  const before: Curve | null =
    previous &&
    curveOf(run, previous, Number.POSITIVE_INFINITY, perBin).filter(
      ([at]) => at <= edges.length - 1,
    )
  const beforeNow = previous
    ? binOf(ledger, rows, run.at, previous[0], timeAt(previous, place))
    : null

  const hasAhead = view.period === "month" || view.period === "today"
  const points = hasAhead ? aheadOf(run, now, end, isDaily ? DAY : HOUR) : []
  const ahead: Curve | null = hasAhead
    ? points.map(({ at, more }) => [placeOf(edges, at), total.cost + more])
    : null

  // What may be spent is counted over everything, whatever is filtered.
  const outlook = aheadOf(whole, now, now + OUTLOOK, DAY)
  const runsOut = tiles.find((tile) => tile.runsOutAt)?.runsOutAt
  const cap = view.period === "month" ? limit?.monthly : null
  const capAt = cap ? whenSpent(outlook, cap.max - cap.spent) : undefined
  const stops: Stop[] = [
    ...(runsOut ? [{ at: runsOut, label: "Balance runs out" }] : []),
    ...(capAt ? [{ at: capAt, label: "Limit reached" }] : []),
  ].sort((a, b) => a.at - b.at)
  const stop = isFiltered || !hasAhead ? undefined : stops[0]

  const sinceFirst = placeOf(edges, Math.max(period.from, whole.at[0] ?? now))
  const days = Math.max(1, bins.length - Math.floor(sinceFirst))

  const chosen = edges.indexOf(view.at)
  const alone = chosen >= 0 && chosen < bins.length ? chosen : -1
  const from = alone >= 0 ? edges[alone] : start
  const until = alone >= 0 ? edges[alone + 1] : now + 1
  const byDay = sessionDays(ledger, rows, from, until)
  const ranIn = (days: SessionDay[]) =>
    new Set(days.flatMap((day) => day.rows.map((row) => row.session))).size
  const count = ranIn(byDay)
  const isNarrowed = isFiltered || alone >= 0
  const all = isNarrowed
    ? ranIn(sessionDays(ledger, everything, start, now + 1))
    : count

  const chips = chipsOf(
    {
      ...view,
      model: models[picks.model]?.name ?? "",
      agent: agents[picks.agent]?.name ?? "",
      at: alone >= 0 ? view.at : Number.NaN,
    },
    period,
    go,
  )
  const modelShares = sharesOf(ledger, ledger.modelOf, besideModel, from, until)
  const agentShares = sharesOf(ledger, ledger.agentOf, besideAgent, from, until)
  const allOf = (laneOf: Int16Array, most: number) =>
    rowsOf(sharesOf(ledger, laneOf, everything, start, now + 1), most)
  const room: [models: Rows, agents: Rows] = [
    allOf(ledger.modelOf, MOST.models),
    allOf(ledger.agentOf, MOST.agents),
  ]
  useRemember(view.period, held, room)

  const onEscape = useEffectEvent((event: KeyboardEvent) => {
    if (event.key !== "Escape" || event.defaultPrevented) return
    if ((event.target as Element).closest?.("[role=dialog]")) return
    chips[0]?.onDismiss()
  })
  useEffect(() => {
    document.addEventListener("keydown", onEscape)
    return () => document.removeEventListener("keydown", onEscape)
  }, [])

  return (
    <ArrivalContext value={arrival}>
      <div ref={page} className={`otari-bleed @container -mt-(--air) ${PADS}`}>
        <h1 className="text-title sr-only">Activity</h1>
        {notice}
        <Header {...{ view, go, period, held, now, chips }}>
          <span data-arrives>
            {isNarrowed ? `${formatCount(count)} of ` : null}
            {counted(all, "session", "sessions")}
          </span>
        </Header>

        <div className="relative isolate">
          <Charts
            key={`${view.period}${start}`}
            {...{ period, bins, curve, before, ahead, stop, now }}
            {...{ ledger, sessionsOf }}
            whole={total}
            slowest={slowestOf(total, bins)}
            failedBefore={
              beforeNow
                ? {
                    name: previousName(period, place),
                    failed: beforeNow.failed,
                  }
                : null
            }
            cap={isFiltered ? undefined : cap?.max}
            picked={alone}
            onPick={(next) =>
              go({ at: next === alone ? Number.NaN : edges[next] })
            }
            shares={modelShares}
            room={room[0]}
            model={picks.model}
            onModel={(lane) =>
              go({ model: lane < 0 ? "" : keyOf(models[lane]) })
            }
            money={
              <Money
                {...{ period, now, tiles, limit, days }}
                spent={total.cost}
                curve={curve}
                before={
                  previous && before
                    ? {
                        byNow: spentIn(
                          run,
                          previous[0],
                          timeAt(previous, place),
                        ),
                        all: spentIn(
                          run,
                          previous[0],
                          previous[previous.length - 1],
                        ),
                      }
                    : null
                }
                heading={ahead?.[ahead.length - 1][1]}
                busiest={bins.reduce(
                  (most, one, i) => (one.cost > bins[most].cost ? i : most),
                  0,
                )}
                bins={bins}
              />
            }
            beside={
              <>
                <Breakdown
                  title="Agents"
                  lanes={agents}
                  shares={agentShares}
                  most={MOST.agents}
                  room={room[1]}
                  picked={picks.agent}
                  onPick={(lane) =>
                    go({ agent: lane < 0 ? "" : keyOf(agents[lane]) })
                  }
                  mark={({ lane }) => ({
                    icon: <HarnessMark harness={agents[lane].id} step={14} />,
                    bar: "bg-chart-cat-other",
                  })}
                />
                <Link
                  to="/models"
                  className={`${COMPARE} hover:text-foreground focus-visible:otari-focus-ring`}
                >
                  Compare model costs
                </Link>
              </>
            }
          />
          <SessionList
            key={`${view.period}${view.at}`}
            {...{ ledger, now }}
            days={byDay}
          />
          <StandInsLeaving {...{ period, now, tiles }} rows={room} />
        </div>
      </div>
    </ArrivalContext>
  )
}
