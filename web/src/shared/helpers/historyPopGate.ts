/**
 * A first look at every `popstate`, before the router's own listener.
 *
 * Listeners on `window` run in the order they were added, capturing or not, so
 * the only way to see a pop before the router does is to listen before it
 * exists: `app/historyPopGateOnLoad.ts` installs this ahead of the router
 * module. A hold that takes the pop stops it there, and the router never
 * hears of it.
 */

/** Looks at a pop as it arrives; true when it took the pop for itself. */
type PopHold = (event: PopStateEvent) => boolean

const holds = new Set<PopHold>()
let installed = false

export function installHistoryPopGate(page: Pick<Window, "addEventListener">) {
  if (installed) return
  installed = true
  page.addEventListener("popstate", (event) => {
    for (const hold of holds) {
      if (hold(event)) {
        event.stopImmediatePropagation()
        return
      }
    }
  })
}

/** Adds a hold until the returned function removes it. */
export function holdHistoryPops(hold: PopHold): () => void {
  // Late, a pop reaches the router first: still held, but the router has
  // started on it. Only a page that never ran the on-load install gets here.
  installHistoryPopGate(window)
  holds.add(hold)
  return () => {
    holds.delete(hold)
  }
}
