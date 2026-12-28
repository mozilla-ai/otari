import { createContext, use, useEffect, useState } from "react"

/** The days so far are drawn first, then where they are heading. */
const DRAW = 900
const AHEAD_FROM = 620
const AHEAD = 480
export const ARRIVAL = AHEAD_FROM + AHEAD

/** A frame that took longer than this is not skipped over: the drawing waits for it. */
const FRAME = 34
/** The stand-ins come up only after a moment, and are up by this one. */
const SEEN = 450
/** How much faster the rest is drawn once somebody has begun to use the page. */
const HURRY = 5

/** The page drawing itself once, after a wait. One clock for everything in it. */
export interface Arrival {
  /** How far it has got, in milliseconds. */
  at: (frame: number) => number
  /** Where it is without moving on, for what mounts part of the way. */
  soFar: () => number
  hurry: () => void
  finish: () => void
  /** Whether the wait was long enough to have shown what stood in for the page. */
  wasSeen: () => boolean
}

export function newArrival(): Arrival {
  const since = performance.now()
  let elapsed = 0
  let last: number | undefined
  let rate = 1
  return {
    at: (frame) => {
      elapsed += Math.min(FRAME, Math.max(0, frame - (last ?? frame))) * rate
      last = frame
      return Math.min(elapsed, ARRIVAL)
    },
    soFar: () => Math.min(elapsed, ARRIVAL),
    hurry: () => {
      rate = HURRY
    },
    finish: () => {
      elapsed = ARRIVAL
    },
    wasSeen: () => performance.now() - since > SEEN,
  }
}

export const ArrivalContext = createContext<Arrival | null>(null)

const isStill = () =>
  window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false

/** Starts steeply and settles, as a hand does at the end of a stroke. */
const eased = (share: number) => 1 - (1 - Math.min(1, Math.max(0, share))) ** 4

export interface Drawn {
  isWhole: boolean
  /** Of the way from the start to now. */
  front: number
  /** Of the way from now to the end. */
  ahead: number
}

const WHOLE: Drawn = { isWhole: true, front: 1, ahead: 1 }

/** How much of a chart is drawn. Whole at once, but for the page's one arrival. */
export function useDrawn(): Drawn {
  const arrival = use(ArrivalContext)
  const [elapsed, setElapsed] = useState(() =>
    arrival && !isStill() ? arrival.soFar() : ARRIVAL,
  )
  const isWhole = !arrival || elapsed >= ARRIVAL
  useEffect(() => {
    if (!arrival || isWhole) return
    let frame = requestAnimationFrame(function draw(time) {
      setElapsed(arrival.at(time))
      frame = requestAnimationFrame(draw)
    })
    return () => cancelAnimationFrame(frame)
  }, [arrival, isWhole])
  if (isWhole) return WHOLE
  return {
    isWhole,
    front: eased(elapsed / DRAW),
    ahead: eased((elapsed - AHEAD_FROM) / AHEAD),
  }
}

/** The mark a day has before what it came to is known. */
export const STUB = 3
/** The share of the drawing one bar takes to rise. */
const RISE = 0.14

/** How far a bar has risen: each as the line comes by, the last as it lands. */
export function risen({ front, isWhole }: Drawn, bar: number, bars: number) {
  if (isWhole) return 1
  const from = (bar / Math.max(1, bars - 1)) * (1 - RISE)
  return 1 - (1 - Math.min(1, Math.max(0, (front - from) / RISE))) ** 2
}

/** A bar's height on its way from the mark it had to its own. A day of nothing has none. */
export const grown = (height: number, share: number) =>
  share === 1 || height <= 0 ? height : share && STUB + (height - STUB) * share
