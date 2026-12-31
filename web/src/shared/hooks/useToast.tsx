import {
  createContext,
  type ReactNode,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react"
import { Toaster } from "@/design-system/feedback/Toaster"
import {
  type ToastInput,
  useToastQueue,
} from "@/design-system/feedback/useToastQueue"

interface Toasts {
  /**
   * Raises a toast and returns its id, or "" when the session it was handed
   * out in has ended. See `design/feedback.md`, "Toast".
   */
  show: (input: ToastInput) => string
  /** Takes a toast away before its time, once what it offers no longer holds. */
  dismiss: (id: string) => void
}

const Context = createContext<Toasts | null>(null)

/**
 * Holds the app's one toast queue and mounts the `Toaster` that shows it.
 *
 * `session` names whose actions the toasts describe. When it changes (a sign
 * out), every toast goes, and a `show` handed out before the change does
 * nothing, so no label or Undo outlives the session it belongs to, even one
 * from a request that lands after it.
 */
export function ToastProvider({
  children,
  session,
}: {
  children: ReactNode
  session?: unknown
}) {
  const { toasts, show, dismiss } = useToastQueue()
  // A fresh object for each session, so a handle from one that ended stays
  // refused even when `session` later returns to the value it had then.
  const [era, setEra] = useState(() => ({ session }))
  if (!Object.is(era.session, session)) setEra({ session })
  const live = useRef(era)
  useEffect(() => {
    if (live.current === era) return
    live.current = era
    for (const toast of toasts) dismiss(toast.id)
  })
  const showInSession = (input: ToastInput) =>
    live.current === era ? show(input) : ""
  return (
    <Context.Provider value={{ show: showInSession, dismiss }}>
      {children}
      <Toaster toasts={toasts} onDismiss={dismiss} />
    </Context.Provider>
  )
}

export function useToast(): Toasts {
  const value = useContext(Context)
  if (value === null) {
    throw new Error("useToast must be used within a ToastProvider")
  }
  return value
}
