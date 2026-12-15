import {
  createContext,
  type ReactNode,
  useContext,
  useEffect,
  useRef,
} from "react"
import { Toaster } from "@/design-system/feedback/Toaster"
import {
  type ToastInput,
  useToastQueue,
} from "@/design-system/feedback/useToastQueue"

interface Toasts {
  /** Raises a toast and returns its id. See `design/feedback.md`, "Toast". */
  show: (input: ToastInput) => string
}

const Context = createContext<Toasts | null>(null)

/**
 * Holds the app's one toast queue and mounts the `Toaster` that shows it.
 *
 * `session` names whose actions the toasts describe. When it changes (a sign
 * out), every toast goes, so no label or Undo outlives the session it belongs to.
 */
export function ToastProvider({
  children,
  session,
}: {
  children: ReactNode
  session?: unknown
}) {
  const { toasts, show, dismiss } = useToastQueue()
  const seen = useRef(session)
  useEffect(() => {
    if (Object.is(seen.current, session)) return
    seen.current = session
    for (const toast of toasts) dismiss(toast.id)
  })
  return (
    <Context.Provider value={{ show }}>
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
