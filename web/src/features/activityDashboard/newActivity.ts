import { type ComponentType, useSyncExternalStore } from "react"

/** The new page while it is switched on. In memory, so a reload switches it off. */
let page: ComponentType | null = null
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
  page = page ? null : (await import("./DashboardPage")).DashboardPage
  for (const listener of listeners) listener()
}
