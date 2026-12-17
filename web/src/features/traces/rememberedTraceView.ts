import type { NavView } from "./NavHeader"

// Which navigator view (Tree or Timeline) this browser last chose in the trace
// peek. Browser storage, best-effort, like the Playground's remembered model:
// it is where this browser left off, and losing it only costs a click.

const KEY = "otari.traces.navView"

function isNavView(value: unknown): value is NavView {
  return value === "tree" || value === "timeline"
}

/** The last chosen view, or Tree when there is none or it cannot be read. */
export function readRememberedNavView(): NavView {
  try {
    const stored = window.localStorage.getItem(KEY)
    return isNavView(stored) ? stored : "tree"
  } catch {
    // A private window or a blocked-storage policy throws here.
    return "tree"
  }
}

/** Remember the chosen view. Best-effort. */
export function rememberNavView(view: NavView): void {
  try {
    window.localStorage.setItem(KEY, view)
  } catch {
    // Quota or a blocked policy: the next visit starts on Tree.
  }
}
