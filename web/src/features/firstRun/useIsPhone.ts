import { useSyncExternalStore } from "react"

// Any window under the page's `md` breakpoint, touch or not: a terminal
// command or an agent prompt is no use at that width, and a narrow desktop
// window widened past it swaps back to the fork live.
const PHONE = "(max-width: 767px)"
const FINE_POINTER = "(pointer: fine)"

function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (onChange) => {
      if (typeof window.matchMedia !== "function") return () => undefined
      const list = window.matchMedia(query)
      // Safari below 14 has only the deprecated pair.
      if (list.addEventListener) {
        list.addEventListener("change", onChange)
        return () => list.removeEventListener("change", onChange)
      }
      list.addListener(onChange)
      return () => list.removeListener(onChange)
    },
    () =>
      typeof window.matchMedia === "function" &&
      window.matchMedia(query).matches,
    () => false,
  )
}

/** Whether the window is phone-sized, where a first request has nowhere to run. */
export function useIsPhone(): boolean {
  return useMedia(PHONE)
}

/** Whether the main pointer is a mouse: a narrow window may be a computer after all. */
export function useHasFinePointer(): boolean {
  return useMedia(FINE_POINTER)
}
