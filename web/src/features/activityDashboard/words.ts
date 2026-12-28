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

/** How long one call took, to a tenth where a second is most of it. */
export const lasted = (ms: number) =>
  ms < 9950 ? `${Math.max(0.1, ms / SECOND).toFixed(1)}s` : clocked(ms)

export const counted = (count: number, one: string, many: string) =>
  `${formatCount(count)} ${count === 1 ? one : many}`

export const capital = (words: string) =>
  words.replace(/^./, (first) => first.toUpperCase())
