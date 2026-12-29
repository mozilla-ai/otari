/** How long a page is given to load the setting it was opened for. */
const WAIT_MS = 5_000
const MARK_MS = 2_000

const NAMED =
  "h2, h3, label, legend, dt, th, code, button, [role=tab], [role=radio], [data-slot=label]"

/** A name as the page may dress it: "Rate limit rules (3)", "Name *". */
function plain(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .trim()
    .replace(/( \(optional\))?( ?\(\d+\)| ?\*|…|:)*$/, "")
}

let stop = () => {}

/**
 * Scrolls the page to the setting of this name and outlines it for a moment,
 * waiting for it when the page is still loading. Gives up when the reader
 * moves first, and leaves the page at its top when the name is not on it, as
 * one in a dialog is not.
 */
export function revealSetting(main: HTMLElement, label: string) {
  stop()
  const find = () =>
    [...main.querySelectorAll<HTMLElement>(NAMED)].find(
      (one) =>
        plain(one.textContent ?? "") === label &&
        // Not one a closed disclosure hides.
        (one.checkVisibility?.() ?? true),
    )
  const attempt = () => {
    const found = find()
    if (!found) return false
    stop()
    // jsdom has no `scrollIntoView`.
    found.scrollIntoView?.({ block: "center" })
    found.dataset.found = ""
    setTimeout(() => delete found.dataset.found, MARK_MS)
    return true
  }
  const observer = new MutationObserver(() => attempt())
  const timer = setTimeout(() => stop(), WAIT_MS)
  const moves = ["wheel", "pointerdown", "keydown"] as const
  stop = () => {
    observer.disconnect()
    clearTimeout(timer)
    for (const move of moves) window.removeEventListener(move, stop)
    stop = () => {}
  }
  // After this turn, so the press that chose the result is not a move.
  setTimeout(() => {
    if (attempt()) return
    for (const move of moves) window.addEventListener(move, stop)
    observer.observe(main, { childList: true, subtree: true })
  })
}
