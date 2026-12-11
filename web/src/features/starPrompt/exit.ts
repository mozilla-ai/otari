import type { StarPromptMode } from "@/features/starPrompt/useStarPrompt"
import { prefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"

/** How long the panel takes to leave, and how far it drifts. */
const EXIT_MS = 180
const EXIT_DISTANCE_PX = 6
/** Under reduced motion the panel fades, without moving. */
const REDUCED_EXIT_MS = 150

const SIDEBAR_ACTIVE_ROW = 'nav[aria-label="Sidebar"] a[aria-current="page"]'
const MAIN_CONTENT = "main-content"

/**
 * Fades the panel out and resolves when it has left, or at once when there is
 * nothing to animate: a test environment without the Web Animations API.
 *
 * Under reduced motion it fades in place over `REDUCED_EXIT_MS`: no movement,
 * but the departure still reads.
 */
export function playExit(element: HTMLElement | null): Promise<void> {
  if (element === null) return Promise.resolve()
  if (typeof element.animate !== "function") return Promise.resolve()
  const reduced = prefersReducedMotion()
  const animation = element.animate(
    reduced
      ? [{ opacity: 1 }, { opacity: 0 }]
      : [
          { opacity: 1, transform: "translateY(0)" },
          { opacity: 0, transform: `translateY(${EXIT_DISTANCE_PX}px)` },
        ],
    {
      duration: reduced ? REDUCED_EXIT_MS : EXIT_MS,
      easing: "ease-out",
      fill: "forwards",
    },
  )
  return animation.finished.then(
    () => undefined,
    () => undefined,
  )
}

/**
 * Resolves once the dashboard tab is visible.
 *
 * The star button opens GitHub in a new tab, so this tab hides a beat after it
 * is pressed. A burst that started just before that would play unseen, so it is
 * taken away and replayed through this.
 */
export function whenVisible(): Promise<void> {
  if (
    typeof document === "undefined" ||
    document.visibilityState !== "hidden"
  ) {
    return Promise.resolve()
  }
  return new Promise((resolve) => {
    const onChange = () => {
      if (document.visibilityState !== "visible") return
      document.removeEventListener("visibilitychange", onChange)
      resolve()
    }
    document.addEventListener("visibilitychange", onChange)
  })
}

/**
 * Puts focus where the panel was, once it is gone: the rail's current row on a
 * desk, the page's main region on a phone. Never leaves it on the document.
 *
 * Only when focus is still in the panel or already lost: the exit can end
 * seconds after the press, once the person is back from GitHub, and by then
 * focus they placed elsewhere is theirs.
 */
export function focusAfterRemoval(
  mode: StarPromptMode,
  panel: HTMLElement | null,
): void {
  const active = document.activeElement
  const focusIsLost = active === null || active === document.body
  if (!focusIsLost && !panel?.contains(active)) return
  if (mode === "docked") {
    const row = document.querySelector<HTMLElement>(SIDEBAR_ACTIVE_ROW)
    // A row inside a closed group takes no focus, so check before stopping.
    row?.focus()
    if (row !== null && document.activeElement === row) return
  }
  document.getElementById(MAIN_CONTENT)?.focus()
}
