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

/** To what `clocked` says of it. */
const heard = (ms: number) => {
  const seconds = Math.round(ms / SECOND)
  if (seconds < 60) return seconds * SECOND
  const rounded = Math.round(ms / MINUTE) * MINUTE
  return rounded >= 100 * HOUR ? Math.floor(rounded / HOUR) * HOUR : rounded
}

/** What is left of `whole` beside `part`, so that the three figures add up. */
export const clockedRest = (whole: number, part: number) =>
  clocked(heard(whole) - heard(part))

/** "1h", for a gridline. */
export const clockedRound = (ms: number) => clocked(ms).replace(/ 0m$/, "")

export const counted = (count: number, one: string, many: string) =>
  `${formatCount(count)} ${count === 1 ? one : many}`

export const capital = (words: string) =>
  words.replace(/^./, (first) => first.toUpperCase())
