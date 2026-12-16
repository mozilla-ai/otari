import { useEffect, useRef, useState } from "react"

/** One toast in a queue. `id` is the queue's; every other field is `Toast`'s. */
export type ToastItem = {
  id: string
  title: string
  description?: string
  actionLabel?: string
  onAction?: () => void
  durationMs?: number
  /** Set while it plays its exit, before the queue lets go of it. */
  isLeaving?: boolean
}

export type ToastInput = Omit<ToastItem, "id" | "isLeaving">

/** Matches `.otari-toaster-item`'s exit transition in `design-system.css`. */
export const TOAST_EXIT_MS = 180

let nextId = 0

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  )
}

/**
 * The state behind a `Toaster`: a list, oldest first, and the two ways it moves.
 *
 * A hook rather than a module-level store, because this layer holds no state of
 * its own: the app decides where the queue lives (a provider in `shared/`, so
 * any page can raise one) and hands it to the `Toaster` it mounts.
 */
export function useToastQueue() {
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>())

  useEffect(() => {
    const pending = timers.current
    return () => {
      for (const timer of pending) clearTimeout(timer)
    }
  }, [])

  const show = (input: ToastInput): string => {
    nextId += 1
    const id = `toast-${nextId}`
    setToasts((current) => [...current, { ...input, id }])
    return id
  }

  /** Plays the exit, then drops it. A second call for the same id does nothing. */
  const dismiss = (id: string) => {
    setToasts((current) =>
      current.map((toast) =>
        toast.id === id ? { ...toast, isLeaving: true } : toast,
      ),
    )
    const timer = setTimeout(
      () => {
        timers.current.delete(timer)
        setToasts((current) => current.filter((toast) => toast.id !== id))
      },
      prefersReducedMotion() ? 0 : TOAST_EXIT_MS,
    )
    timers.current.add(timer)
  }

  return { toasts, show, dismiss }
}
