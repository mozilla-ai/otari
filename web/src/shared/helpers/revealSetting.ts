/** How long the page is followed while it loads. */
const FOLLOW_MS = 5_000
const MARK_MS = 2_000

const NAMED =
  "h2, h3, label, legend, dt, th, code, button, p, [role=tab], [role=radio], [data-slot=label]"

/** Sent before a setting is looked for, so a page can drop a filter hiding it. */
export const REVEAL_SETTING_EVENT = "otari:reveal-setting"

/** A name as the page may dress it: "Rate limit rules (3)", "Name *". */
function plain(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .trim()
    .replace(/( \(optional\))?( ?\(\d+\)| ?\*|…|:)*$/, "")
}

function find(main: HTMLElement, label: string): HTMLElement | undefined {
  const isShown = (one: HTMLElement) => one.checkVisibility?.() ?? true
  return (
    [...main.querySelectorAll<HTMLElement>(NAMED)].find(
      (one) => plain(one.textContent ?? "") === label && isShown(one),
    ) ??
    [...main.querySelectorAll<HTMLElement>("[aria-label]")].find(
      (one) => one.getAttribute("aria-label") === label && isShown(one),
    )
  )
}

let stop = () => {}
let unmark = () => {}

function mark(element: HTMLElement) {
  unmark()
  element.dataset.found = ""
  const timer = setTimeout(() => unmark(), MARK_MS)
  unmark = () => {
    clearTimeout(timer)
    delete element.dataset.found
    unmark = () => {}
  }
}

/**
 * Scrolls the page to the setting of this name and outlines it for a moment,
 * keeping it in view while the page loads around it. Ends when the reader moves
 * or leaves. A setting in a dialog is not on the page, which stays at its top.
 */
export function revealSetting(main: HTMLElement, label: string) {
  stop()
  window.dispatchEvent(new Event(REVEAL_SETTING_EVENT))
  const { pathname } = window.location
  let shown: HTMLElement | undefined

  const follow = () => {
    if (window.location.pathname !== pathname) {
      stop()
      unmark()
      return
    }
    const found = find(main, label)
    if (!found) return
    // jsdom has no `scrollIntoView`.
    found.scrollIntoView?.({ block: "center" })
    if (found === shown) return
    shown = found
    mark(found)
  }

  const observer = new MutationObserver(follow)
  const moves = ["wheel", "pointerdown", "keydown"] as const
  const timers = [
    // After this turn, so the press that chose the result is not a move.
    setTimeout(() => {
      for (const move of moves) window.addEventListener(move, stop)
      observer.observe(main, { childList: true, subtree: true })
      follow()
    }),
    setTimeout(() => stop(), FOLLOW_MS),
  ]
  stop = () => {
    observer.disconnect()
    for (const timer of timers) clearTimeout(timer)
    for (const move of moves) window.removeEventListener(move, stop)
    stop = () => {}
  }
}
