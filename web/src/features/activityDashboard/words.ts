import { formatCount } from "@/shared/helpers/format"
import { HOUR, MINUTE, SECOND } from "./time"

/** "1h 42m", for a figure rather than a sentence. */
export function clocked(ms: number): string {
  const seconds = Math.round(ms / SECOND)
  if (seconds < 60) return `${seconds}s`
  const rounded = Math.round(ms / MINUTE) * MINUTE
  const hours = Math.floor(rounded / HOUR)
  const minutes = Math.floor((rounded % HOUR) / MINUTE)
  if (!hours) return `${minutes}m`
  return hours >= 100 ? `${formatCount(hours)}h` : `${hours}h ${minutes}m`
}

/** "1h", for a gridline. */
export const clockedRound = (ms: number) => clocked(ms).replace(/ 0m$/, "")

/** What `clocked` leaves out of a time this long is less than one of these. */
function unitOf(ms: number) {
  if (Math.round(ms / SECOND) < 60) return { unit: SECOND, under: "<1s" }
  return Math.round(ms / MINUTE) * MINUTE < 100 * HOUR
    ? { unit: MINUTE, under: "<1m" }
    : { unit: HOUR, under: "<1h" }
}

/** A part of `whole` and the rest of it, as finely as `clocked` says `whole`, so that the three add up. */
export function clockedParts(whole: number, part: number) {
  const { unit, under } = unitOf(whole)
  const all =
    unit === HOUR
      ? Math.floor(Math.round(whole / MINUTE) / 60)
      : Math.round(whole / unit)
  const some = Math.min(Math.round(part / unit), all)
  const say = (units: number) => {
    if (!units) return under
    return (unit === HOUR ? clockedRound : clocked)(units * unit)
  }
  return { part: say(some), rest: say(all - some) }
}

export const counted = (count: number, one: string, many: string) =>
  `${formatCount(count)} ${count === 1 ? one : many}`

export const capital = (words: string) =>
  words.replace(/^./, (first) => first.toUpperCase())
