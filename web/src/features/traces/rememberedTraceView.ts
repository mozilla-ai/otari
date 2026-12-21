import {
  readRememberedChoice,
  rememberChoice,
} from "@/shared/helpers/rememberedChoice"
import type { NavView } from "./NavHeader"

// Which navigator view (Tree or Timeline) this browser last chose in the trace
// peek. Browser storage, best-effort, like the Playground's remembered model:
// it is where this browser left off, and losing it only costs a click.

const KEY = "otari.traces.navView"

function isNavView(value: string): value is NavView {
  return value === "tree" || value === "timeline"
}

/** The last chosen view, or Tree when there is none or it cannot be read. */
export function readRememberedNavView(): NavView {
  return readRememberedChoice(KEY, isNavView) ?? "tree"
}

export function rememberNavView(view: NavView): void {
  rememberChoice(KEY, view)
}
