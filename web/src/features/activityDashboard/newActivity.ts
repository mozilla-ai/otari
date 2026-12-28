import { type ComponentType, useSyncExternalStore } from "react"

/** The new page while it is switched on. In memory, so a reload switches it off. */
let page: ComponentType | null = null
/** What was asked for last, which its code may still be on its way for. */
let isAsked = false
const listeners = new Set<() => void>()

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export const newActivity = () => page

export const useNewActivity = () => useSyncExternalStore(subscribe, newActivity)

/** The page on screen stays until the other one's code has come. */
export async function swapActivity() {
  isAsked = !isAsked
  if (isAsked) {
    const loaded = await import("./DashboardPage").catch((error) => {
      isAsked = false
      throw error
    })
    if (!isAsked) return
    page = loaded.DashboardPage
  } else {
    page = null
  }
  for (const listener of listeners) listener()
}
