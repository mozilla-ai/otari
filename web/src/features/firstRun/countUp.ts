/**
 * The receipt's figures counting up from zero to what the request took.
 *
 * Driven by `requestAnimationFrame` off one clock the page starts at the
 * wave's handover (`landingPhase.ts`), so every figure lands on the same
 * frame; its length is `--first-run-count` in `firstRun.css`. The curve is
 * an exponential ease-out: most of the distance goes in the first fifth, then
 * a long soft landing, so the last digits settle rather than stop.
 *
 * Each frame shows the value floored to the final value's last place, which
 * keeps the count monotonic: it never overshoots and the last digit never
 * flickers. A sub-cent cost of 0.000008 still visibly counts, in a few large
 * early steps, then rests on its final digit.
 */

import { useEffect, useLayoutEffect, useState } from "react"
import { useLandingPhaseValue } from "./landingPhase"

/** `1 - 2^(-10t)`, reaching exactly 1 at the end. */
export function easeOutExpo(t: number): number {
  return t >= 1 ? 1 : 1 - 2 ** (-10 * t)
}

/** `value` at `progress` along the count, floored to `step` so it never passes the end. */
export function countedValue(
  value: number,
  progress: number,
  step: number,
): number {
  if (progress >= 1) return value
  const raw = value * easeOutExpo(Math.max(0, progress))
  return Math.min(value, Math.floor(raw / step + 1e-9) * step)
}

/**
 * The value to draw for a figure whose final value is `value`, with `step`
 * its last shown place. The final value at once without a fresh landing, or
 * under reduced motion (which has no landing animation); zero until the count
 * starts. A value that arrives after the count started counts once from its
 * arrival.
 */
export function useCountUp(value: number, step: number): number {
  const { animates, count } = useLandingPhaseValue()
  const [now, setNow] = useState(() => performance.now())
  // When this figure's own count starts: the page's clock, or later if its
  // value came later. Undefined until started (0 is a valid timestamp).
  const [start, setStart] = useState<number | undefined>(undefined)
  useLayoutEffect(() => {
    if (count && start === undefined) {
      setStart(Math.max(count.from, performance.now()))
    }
  }, [count, start])
  const duration = count?.duration ?? 0
  const progress = !animates
    ? 1
    : start === undefined
      ? 0
      : duration <= 0
        ? 1
        : (now - start) / duration

  useEffect(() => {
    if (progress >= 1 || start === undefined) return
    // A tab in the background gets no frames; on its return the first one is
    // past the end, and the final value shows.
    const frame = requestAnimationFrame(setNow)
    return () => cancelAnimationFrame(frame)
  }, [progress, start])

  return countedValue(value, progress, step)
}
