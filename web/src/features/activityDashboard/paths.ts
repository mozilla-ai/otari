import { HOUR, MINUTE, SECOND } from "./time"

export type Point = readonly [x: number, y: number]

const short = (value: number) => Number(value.toFixed(1))

/** The slope at each point that keeps a curve from rising past one (Fritsch-Carlson). */
function leanOf(points: readonly Point[]) {
  const run = points.slice(1).map((one, i) => one[0] - points[i][0])
  const slope = run.map((width, i) =>
    width ? (points[i + 1][1] - points[i][1]) / width : 0,
  )
  return points.map((_, i) => {
    if (i === 0) return slope[0]
    if (i === slope.length) return slope[i - 1]
    if (slope[i - 1] * slope[i] <= 0) return 0
    const [before, after] = [run[i - 1], run[i]]
    return (
      (3 * (before + after)) /
      ((2 * after + before) / slope[i - 1] + (after + 2 * before) / slope[i])
    )
  })
}

/** A curve through every point that never rises past one. */
export function smooth(points: readonly Point[]): string {
  if (points.length < 2) return ""
  const lean = leanOf(points)
  return points.slice(1).reduce(
    (path, to, i) => {
      const from = points[i]
      const width = to[0] - from[0]
      return `${path}C${[
        from[0] + width / 3,
        from[1] + (lean[i] * width) / 3,
        to[0] - width / 3,
        to[1] - (lean[i + 1] * width) / 3,
        to[0],
        to[1],
      ]
        .map(short)
        .join(" ")}`
    },
    `M${short(points[0][0])} ${short(points[0][1])}`,
  )
}

/** How high that curve is at `x`. */
export function heightAt(points: readonly Point[], x: number): number {
  const next = points.findIndex((one) => one[0] >= x)
  if (next < 0) return points[points.length - 1]?.[1] ?? 0
  if (next === 0) return points[0][1]
  const [from, to] = [points[next - 1], points[next]]
  const lean = leanOf(points)
  const width = to[0] - from[0]
  const t = (x - from[0]) / width
  const u = 1 - t
  return (
    u ** 3 * from[1] +
    3 * u * u * t * (from[1] + (lean[next - 1] * width) / 3) +
    3 * u * t * t * (to[1] - (lean[next] * width) / 3) +
    t ** 3 * to[1]
  )
}

/** A bar on whole pixels, one pixel tall at least where there is anything. */
export function barOf(
  middle: number,
  width: number,
  foot: number,
  height: number,
): string {
  if (height <= 0) return ""
  const base = Math.round(foot)
  const top = Math.min(base - 1, Math.round(foot - height))
  return `M${Math.round(middle - width / 2)} ${top}h${width}V${base}h-${width}z`
}

/** Bars that fill their days but for a gap to the next, wide enough to be cut and pressed. */
export function barWidth(width: number, bins: number) {
  const room = width / bins
  return Math.max(2, Math.floor(Math.min(room - 1, room * 0.86)))
}

/** Round gridlines under `top`: two or three of them. */
export function gridOf(top: number): number[] {
  if (top <= 0) return []
  const size = 10 ** Math.floor(Math.log10(top))
  const step =
    [0.2, 0.25, 0.5, 1, 2, 2.5, 5].find((one) => top / (one * size) < 4) ?? 5
  const lines: number[] = []
  for (let at = step * size; at < top; at += step * size) lines.push(at)
  return lines
}

const CLOCK = [
  ...[1, 2, 5, 10, 20, 30].map((one) => one * SECOND),
  ...[1, 2, 5, 10, 20, 30].map((one) => one * MINUTE),
  ...[1, 2, 3, 6, 12, 24, 48, 100, 200, 500].map((one) => one * HOUR),
]

/** The longest time under `top` that a clock would call round. */
export const clockUnder = (top: number) =>
  CLOCK.findLast((one) => one < top) ?? CLOCK[0]

/** A round number over `value`, for a line that no bar reaches, nor its word. */
export function roundOver(value: number): number {
  const size = 10 ** Math.floor(Math.log10(value))
  const over = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8].find(
    (one) => one * size >= value,
  )
  return (over ?? 10) * size
}

export const half = (value: number) => Math.round(value) + 0.5
