import { whenVisible } from "@/features/starPrompt/exit"
import { prefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"

/**
 * The moment a Star press plays: the glyph springs, a thin ring grows out of
 * it, and six short rays fly off. Values are the tuned ones, not guesses.
 */

/** The glyph's scale: 1 to peak, back through a small dip, and home. */
const STAR_PEAK = 1.3
const STAR_DIP = 0.95
const STAR_MS = 420

/** One ring, leaving the glyph's center. */
const RING_MS = 450
const RING_FROM = 0.5
const RING_TO = 2.2
const RING_OPACITY = 0.7
const RING_SIZE_PX = 56

/** Six rays, 60 degrees apart, out from the glyph and gone. */
const RAY_COUNT = 6
const RAY_LENGTH_PX = 14
const RAY_WIDTH_PX = 2
const RAY_HEIGHT_PX = 6
const RAY_MS = 380
const RAY_DELAY_MS = 60

const RING_EASE = "cubic-bezier(0.32,0.72,0,1)"
const MOMENT_EASE = "ease-out"

/** Longest of the three, so the caller holds after all of them have landed. */
const MOMENT_MS = Math.max(STAR_MS, RING_MS, RAY_MS + RAY_DELAY_MS)

/** Above the rail and the phone panel, below a dialog's own layer. */
const LAYER_Z_INDEX = "60"

export interface BurstOrigin {
  left: number
  top: number
  width: number
  height: number
}

export interface StarPop {
  /** Resolves when the moment's animations have run their course. */
  done: Promise<void>
  /** Stops the moment where it stands and takes its layer away. */
  cancel: () => void
}

/**
 * Plays the moment once, from the middle of `origin`.
 *
 * Returns null when nothing was drawn: a reader who asked for less motion, or
 * an environment without the Web Animations API, gets no movement at all, and a
 * panel no longer on the page has nothing to play from.
 */
export function playStarPop(
  panel: HTMLElement,
  origin: BurstOrigin,
): StarPop | null {
  if (typeof document === "undefined") return null
  if (!panel.isConnected) return null
  if (prefersReducedMotion()) return null
  if (typeof Element.prototype.animate !== "function") return null

  const star = panel.querySelector<SVGSVGElement>("a svg")
  const starRect = star?.getBoundingClientRect()
  const center = starRect
    ? {
        left: starRect.left + starRect.width / 2,
        top: starRect.top + starRect.height / 2,
      }
    : {
        left: origin.left + origin.width / 2,
        top: origin.top + origin.height / 2,
      }

  const layer = document.createElement("div")
  layer.dataset.slot = "star-pop"
  layer.setAttribute("aria-hidden", "true")
  layer.style.position = "fixed"
  layer.style.inset = "0"
  layer.style.zIndex = LAYER_Z_INDEX
  layer.style.pointerEvents = "none"

  const animations: Animation[] = []

  const starAnimation = star?.animate(
    [
      { transform: "scale(1)", offset: 0 },
      { transform: `scale(${STAR_PEAK})`, offset: 0.35 },
      { transform: `scale(${STAR_DIP})`, offset: 0.7 },
      { transform: "scale(1)", offset: 1 },
    ],
    { duration: STAR_MS, easing: MOMENT_EASE, fill: "forwards" },
  )
  if (starAnimation !== undefined) animations.push(starAnimation)

  const ring = document.createElement("div")
  ring.style.position = "fixed"
  ring.style.left = `${center.left - RING_SIZE_PX / 2}px`
  ring.style.top = `${center.top - RING_SIZE_PX / 2}px`
  ring.style.width = `${RING_SIZE_PX}px`
  ring.style.height = `${RING_SIZE_PX}px`
  ring.style.borderRadius = "999px"
  ring.style.border = "1.5px solid var(--color-primary)"
  ring.style.opacity = "0"
  layer.appendChild(ring)
  animations.push(
    ring.animate(
      [
        { transform: `scale(${RING_FROM})`, opacity: RING_OPACITY },
        { transform: `scale(${RING_TO})`, opacity: 0 },
      ],
      { duration: RING_MS, easing: RING_EASE, fill: "forwards" },
    ),
  )

  for (let index = 0; index < RAY_COUNT; index += 1) {
    const angle = (360 / RAY_COUNT) * index
    const ray = document.createElement("div")
    ray.style.position = "fixed"
    ray.style.left = `${center.left - RAY_WIDTH_PX / 2}px`
    ray.style.top = `${center.top - RAY_HEIGHT_PX / 2}px`
    ray.style.width = `${RAY_WIDTH_PX}px`
    ray.style.height = `${RAY_HEIGHT_PX}px`
    ray.style.borderRadius = "1px"
    ray.style.background = "var(--color-text-on-primary)"
    layer.appendChild(ray)
    animations.push(
      ray.animate(
        [
          { transform: `rotate(${angle}deg) translateY(0)`, opacity: 1 },
          {
            transform: `rotate(${angle}deg) translateY(${-RAY_LENGTH_PX}px)`,
            opacity: 0,
          },
        ],
        {
          duration: RAY_MS,
          delay: RAY_DELAY_MS,
          easing: MOMENT_EASE,
          fill: "forwards",
        },
      ),
    )
  }

  document.body.appendChild(layer)
  let done = () => {}
  const finished = new Promise<void>((resolve) => {
    done = resolve
  })
  const timer = window.setTimeout(() => {
    layer.remove()
    done()
  }, MOMENT_MS)

  return {
    done: finished,
    cancel: () => {
      window.clearTimeout(timer)
      for (const animation of animations) animation.cancel()
      layer.remove()
      done()
    },
  }
}

/**
 * Plays the moment, and makes sure the person actually sees it.
 *
 * The button opens GitHub in a new tab, so this tab hides a beat after the press.
 * A moment that started just before that would play unseen, so it is taken away
 * and played once more when the tab is visible again. Resolves when the moment
 * (or its replay) has run, so the caller holds and exits after it.
 */
export async function celebrateStar(
  panel: HTMLElement | null,
  origin: BurstOrigin,
): Promise<void> {
  if (panel === null) return
  const first = playStarPop(panel, origin)
  if (first === null) return
  if (await interrupted(first)) {
    await whenVisible()
    const replay = playStarPop(panel, origin)
    if (replay === null) return
    await replay.done
    return
  }
  await first.done
}

/** Whether the tab hid before the moment finished; cancels it if so. */
function interrupted(pop: StarPop): Promise<boolean> {
  return new Promise((resolve) => {
    let settled = false
    const finish = (value: boolean) => {
      if (settled) return
      settled = true
      document.removeEventListener("visibilitychange", onVisibility)
      resolve(value)
    }
    const onVisibility = () => {
      if (document.visibilityState !== "hidden") return
      pop.cancel()
      finish(true)
    }
    document.addEventListener("visibilitychange", onVisibility)
    void pop.done.then(() => finish(false))
  })
}
