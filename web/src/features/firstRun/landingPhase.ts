/**
 * Where "It worked" is in its landing.
 *
 * - `arrival`: the wave is carrying the send step away. The receipt is tinted,
 *   the next steps hold their space unseen and take no input. This is also
 *   what the wave pictures as it reveals the page.
 * - `settled`: the tint has gone and the next steps are there. `animates` says
 *   whether it got here from an arrival, so the next steps rise; a landing
 *   with no wave (reduced motion) is settled from its first frame.
 *
 * The page goes from one to the other `--first-run-win-hold` after the wave
 * hands it its input back, which is also when focus moves to the heading.
 * The receipt's figures count up (`count`) once the wave's picture of the
 * page has faded from over it: until then a count would be unseen, or seen
 * twice.
 */

import {
  createContext,
  type RefObject,
  useContext,
  useEffect,
  useState,
} from "react"

export type LandingPhase = {
  phase: "arrival" | "settled"
  animates: boolean
  /** When the figures' shared count started (`performance.now()`), and how long it runs. */
  count: { from: number; duration: number } | null
}

export const LandingPhaseContext = createContext<LandingPhase>({
  phase: "settled",
  animates: false,
  count: null,
})

export function useLandingPhaseValue(): LandingPhase {
  return useContext(LandingPhaseContext)
}

/** A duration from the stylesheet, so script and CSS cannot disagree. */
function cssMs(element: Element, name: string, fallback: number): number {
  const value = getComputedStyle(element).getPropertyValue(name).trim()
  const ms = value.endsWith("ms")
    ? Number.parseFloat(value)
    : value.endsWith("s")
      ? Number.parseFloat(value) * 1_000
      : Number.NaN
  return Number.isFinite(ms) ? ms : fallback
}

/**
 * The phase of a landing the frame is showing: `wavesIn` once a landing has
 * started that the wave carries, `showsLanded` once "It worked" is on screen.
 */
export function useLandingPhase(
  faceRef: RefObject<HTMLDivElement | null>,
  showsLanded: boolean,
  wavesIn: boolean,
): LandingPhase {
  const [isSettled, setIsSettled] = useState(false)
  const [count, setCount] = useState<LandingPhase["count"]>(null)
  useEffect(() => {
    const face = faceRef.current
    if (!showsLanded || !face || isSettled) return
    let timer: ReturnType<typeof setTimeout> | undefined
    let frame = 0
    let delayTimer: ReturnType<typeof setTimeout> | undefined
    const handOver = () => {
      // The heading's own focus, as it arrived, met a page the wave held inert.
      face.querySelector<HTMLElement>("h1")?.focus({ preventScroll: true })
      // The count waits out the wave's picture still fading over the page,
      // then runs from the first frame painted, not from the timer: a busy
      // frame would otherwise eat its fast start, most of its distance.
      // The hold runs from there too, so the next steps never come up over a
      // count that started late.
      const delay = cssMs(face, "--first-run-count-delay", 320)
      const duration = cssMs(face, "--first-run-count", 600)
      const hold = cssMs(face, "--first-run-win-hold", 920)
      delayTimer = setTimeout(() => {
        frame = requestAnimationFrame((from) => {
          setCount({ from, duration })
          timer = setTimeout(
            () => setIsSettled(true),
            Math.max(0, hold - delay),
          )
        })
      }, delay)
    }
    // No wave (reduced motion, or one that never started): nothing to wait for.
    if (!face.hasAttribute("inert")) {
      if (wavesIn) handOver()
      return () => {
        clearTimeout(timer)
        clearTimeout(delayTimer)
        cancelAnimationFrame(frame)
      }
    }
    const observer = new MutationObserver(() => {
      if (face.hasAttribute("inert")) return
      observer.disconnect()
      handOver()
    })
    observer.observe(face, { attributes: true, attributeFilter: ["inert"] })
    return () => {
      observer.disconnect()
      clearTimeout(timer)
      clearTimeout(delayTimer)
      cancelAnimationFrame(frame)
    }
  }, [faceRef, showsLanded, wavesIn, isSettled])
  return {
    phase: wavesIn && !isSettled ? "arrival" : "settled",
    animates: wavesIn,
    count,
  }
}
