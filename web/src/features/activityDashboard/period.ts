import { DAY, dayMonth, HOUR, startOfDay } from "./time"

export type PeriodId = "today" | "7d" | "month" | "all"

/** What a deployment keeps unless it is told otherwise, until this one has said. */
export const USUALLY_HELD = 30
const MOST_HELD = 90

/** How many days there is something to show of, today among them. */
export const daysHeld = (since: number, now: number) =>
  Math.min(MOST_HELD, Math.max(1, Math.round((now - since) / DAY)))

/** The last one is all there is, which is up to how long the deployment keeps a session. */
export const periodsOf = (
  held: number,
): { value: PeriodId; label: string }[] => [
  { value: "today", label: "Today" },
  { value: "7d", label: "7 days" },
  { value: "month", label: "This month" },
  ...(held > 7 ? [{ value: "all" as const, label: `${held} days` }] : []),
]

/** A stretch of time in bins, each one's start and then the last one's end. */
export interface Period {
  id: PeriodId
  edges: number[]
  /** From when there is something to show, where that is later than its first bin. */
  from: number
  /** The stretch it is measured against, where that is held as well. */
  previous: number[] | null
  /** What the stretch and the one before it are called. */
  name: string
  before: string
}

export const dayAfter = (time: number, days: number) =>
  new Date(time).setDate(new Date(time).getDate() + days)

const daysFrom = (start: number, count: number) =>
  Array.from({ length: count + 1 }, (_, i) => dayAfter(start, i))

/** The hours of a local day, which are 23 or 25 where the clocks change. */
const hoursOf = (day: number) => {
  const end = startOfDay(dayAfter(day, 1))
  const count = Math.ceil((end - day) / HOUR)
  return [...Array.from({ length: count }, (_, i) => day + i * HOUR), end]
}

const monthOf = (day: number) => {
  const at = new Date(day)
  const first = new Date(at.getFullYear(), at.getMonth(), 1).getTime()
  const count = new Date(at.getFullYear(), at.getMonth() + 1, 0).getDate()
  return daysFrom(first, count)
}

const monthName = new Intl.DateTimeFormat("en-US", { month: "long" })

export function periodOf(id: PeriodId, now: number, since: number): Period {
  const today = startOfDay(now)
  const held = daysHeld(since, now)
  const drawn = (): Omit<Period, "id" | "from"> => {
    switch (id) {
      case "today": {
        const edges = hoursOf(today)
        return {
          edges,
          // At the same times on the clock, whichever of the two days it changed on.
          previous: edges.map((edge) => dayAfter(edge, -1)),
          name: "Today",
          before: "yesterday",
        }
      }
      case "7d":
        return {
          edges: daysFrom(dayAfter(today, -6), 7),
          previous: daysFrom(dayAfter(today, -13), 7),
          name: "Last 7 days",
          before: "week before",
        }
      case "month": {
        const edges = monthOf(today)
        const previous = monthOf(dayAfter(edges[0], -1))
        return {
          edges,
          previous,
          name: "This month",
          before: monthName.format(previous[0]),
        }
      }
      case "all":
        return {
          edges: daysFrom(dayAfter(today, 1 - held), held),
          previous: null,
          name: `Last ${held} days`,
          before: "",
        }
    }
  }
  const period = drawn()
  const isHeld = period.previous && period.previous[0] >= since
  return {
    id,
    ...period,
    from: Math.max(period.edges[0], since),
    previous: isHeld ? period.previous : null,
  }
}

/** Where an instant falls, counted in bins: 2.5 is halfway through the third. */
export function placeOf(edges: number[], time: number): number {
  const last = edges.length - 1
  if (time <= edges[0]) return 0
  if (time >= edges[last]) return last
  const bin = edges.findIndex((edge) => edge > time) - 1
  return bin + (time - edges[bin]) / (edges[bin + 1] - edges[bin])
}

export function timeAt(edges: number[], place: number): number {
  const last = edges.length - 1
  const bin = Math.min(Math.floor(place), last)
  if (bin === last) return edges[last]
  return edges[bin] + (place - bin) * (edges[bin + 1] - edges[bin])
}

const weekdayDate = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  month: "short",
  day: "numeric",
})
const weekdayDay = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  day: "numeric",
})
const hour = new Intl.DateTimeFormat("en-US", { hour: "numeric" })

/** "Wed, Dec 17", or "2 PM to 3 PM". */
export function binName({ id, edges }: Period, bin: number): string {
  return id === "today"
    ? `${hour.format(edges[bin])} to ${hour.format(edges[bin + 1])}`
    : weekdayDate.format(edges[bin])
}

/** What a date reads as on its own under the axis. */
export const shortDay = (time: number) => {
  const parts = weekdayDay.formatToParts(time)
  const find = (type: string) => parts.find((one) => one.type === type)?.value
  return `${find("weekday")} ${find("day")}`
}

export interface AxisTick {
  place: number
  label: string
  /** Comes up after the rest. */
  isLate?: boolean
}

/** Room for a date such as "Nov 30", the half of its neighbor and a gap, in pixels. */
const LABEL = 72

/** Every few bins, starting at the first. */
export function axisOf({ id, edges }: Period, width: number): AxisTick[] {
  const count = edges.length - 1
  const isNarrow = width < 480
  const every = {
    today: isNarrow ? 6 : 3,
    "7d": isNarrow ? 2 : 1,
    month: isNarrow ? 14 : 7,
    all: Math.max(1, Math.round(count / (isNarrow ? 3 : 6))),
  }[id]
  const label = (time: number) =>
    id === "today"
      ? hour.format(time)
      : id === "7d"
        ? shortDay(time)
        : dayMonth(time)
  const ticks: AxisTick[] = []
  for (let place = 0; place < count; place += every) {
    // The month's end has a label of its own, which a tick this close overlaps.
    if (id === "month" && ((count - place) / count) * width < LABEL) continue
    // A day of a week is wide enough to be named under its middle.
    ticks.push({
      place: id === "7d" ? place + 0.5 : place,
      label: label(edges[place]),
    })
  }
  if (id === "month") {
    ticks.push({ place: count, label: dayMonth(edges[count] - DAY / 2) })
  }
  return ticks
}
