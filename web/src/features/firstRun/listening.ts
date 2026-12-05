import { useEffect, useState } from "react"

/** How long the page waits on a copied command before it offers help. */
export const STILL_LISTENING_SECONDS = 60

/** Whole seconds since `since`, ticking while there is a `since`. A clock on screen, not a poll. */
export function useElapsedSeconds(since: number | undefined): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (since === undefined) return
    setNow(Date.now())
    const tick = setInterval(() => setNow(Date.now()), 1_000)
    return () => clearInterval(tick)
  }, [since])
  return since === undefined
    ? 0
    : Math.max(0, Math.floor((now - since) / 1_000))
}

export function clock(seconds: number): string {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`
}
