import { createContext, type ReactNode, useContext } from "react"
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

/** Holds the app's one toast queue and mounts the `Toaster` that shows it. */
export function ToastProvider({ children }: { children: ReactNode }) {
  const { toasts, show, dismiss } = useToastQueue()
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
