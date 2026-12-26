export const SECOND = 1000
export const MINUTE = 60 * SECOND
export const QUARTER = 15 * MINUTE
export const HOUR = 60 * MINUTE
export const DAY = 24 * HOUR

const clockFormat = new Intl.DateTimeFormat("en-US", {
  hour: "numeric",
  minute: "2-digit",
})
const weekday = new Intl.DateTimeFormat("en-US", { weekday: "long" })
const monthDay = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
})

export const clock = (time: number) => clockFormat.format(time)
export const dayMonth = (time: number) => monthDay.format(time)

export const startOfDay = (time: number) => new Date(time).setHours(0, 0, 0, 0)

export function dayName(time: number, now: number): string {
  const days = Math.round((startOfDay(now) - startOfDay(time)) / DAY)
  if (days === 0) return "Today"
  if (days === 1) return "Yesterday"
  if (days > 1 && days < 7) return weekday.format(time)
  return dayMonth(time)
}
