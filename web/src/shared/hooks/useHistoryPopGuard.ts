import { useEffect, useRef } from "react"
import { holdHistoryPops } from "@/shared/helpers/historyPopGate"

interface HistoryPopGuard {
  /** Whether a pop is held right now. Read when the pop arrives. */
  isActive: () => boolean
  /** Whether going from `from` to `to` leaves what is guarded. A pop that stays passes. */
  isLeaving: (from: URL, to: URL) => boolean
  /** A pop was held: the address is back where it was, so ask. */
  onHeld: () => void
}

/**
 * Hold the browser's Back and Forward on the page's own entry while something
 * would be lost, so the page can ask in its own words with the address still
 * its own.
 *
 * The router's blocker cannot do this for a history button. By the time the
 * `popstate` it acts on fires, the browser has already moved the address. The
 * router then waits for the answer and undoes the move with `history.go()` by
 * a distance it reads from its own index in each entry's state. An entry the
 * router did not write (a `pushState` from a page in front of a session, a
 * fragment link) has no index, so that distance is wrong. `go(0)` then reloads
 * the page behind a native prompt, and a `go()` past either end does nothing,
 * which leaves the router waiting to ignore a pop that never comes, so the next
 * Back slips past it.
 *
 * This takes the pop before the router hears of it (`historyPopGate`) and puts
 * the page's entry back on top with the state the router gave it. The entry
 * the pop reached stays directly behind it, so `history.back()` is the way to
 * leave once the answer is to go.
 */
export function useHistoryPopGuard(guard: HistoryPopGuard): void {
  const latest = useRef(guard)
  latest.current = guard
  // The page's own entry. Read again after each render that finds the address
  // still on the page, by when the router has written the entry's state.
  const home = useRef({ href: "", state: null as unknown })
  useEffect(() => {
    const here = window.location.href
    if (
      home.current.href === "" ||
      !latest.current.isLeaving(new URL(home.current.href), new URL(here))
    ) {
      home.current = { href: here, state: window.history.state }
    }
  })

  useEffect(
    () =>
      holdHistoryPops(() => {
        const { href, state } = home.current
        const to = window.location.href
        const { isActive, isLeaving, onHeld } = latest.current
        if (!isActive() || !isLeaving(new URL(href), new URL(to))) return false
        window.history.pushState(state, "", href)
        onHeld()
        return true
      }),
    [],
  )
}
