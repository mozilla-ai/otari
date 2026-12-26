import { useLayoutEffect, useRef } from "react"
import { ARRIVAL, type Arrival } from "./arrival"

/**
 * Marks the page while it arrives. On the element itself, since a render of the
 * page counts every call. Whoever changes what it shows has seen enough of it.
 */
export function useArriving(arrival: Arrival | null) {
  const page = useRef<HTMLDivElement>(null)
  const settle = () => {
    arrival?.finish()
    delete page.current?.dataset.arriving
  }
  useLayoutEffect(() => {
    const element = page.current
    if (!arrival || !element) return
    element.dataset.arriving = ""
    const timer = setTimeout(() => delete element.dataset.arriving, ARRIVAL)
    return () => clearTimeout(timer)
  }, [arrival])
  return [page, settle] as const
}
