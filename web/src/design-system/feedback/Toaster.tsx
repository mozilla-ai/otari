import {
  type CSSProperties,
  type FocusEvent,
  useEffect,
  useRef,
  useState,
} from "react"
import { Toast } from "@/design-system/feedback/Toast"
import type { ToastItem } from "@/design-system/feedback/useToastQueue"

/** The newest three show; the rest wait behind them, hidden and paused. */
export const TOAST_VISIBLE_LIMIT = 3

/**
 * Where a queue's toasts appear: a stack fixed to the bottom of the viewport,
 * newest in front, each older one peeking 14px above the one before it.
 *
 * Hovering the stack or moving focus into it fans it out and pauses every
 * countdown in it, so nothing leaves while it is being read. Collapsed, only
 * the front toast takes input: the ones behind it are `inert`.
 */
export function Toaster({
  toasts,
  onDismiss,
}: {
  /** Oldest first, as `useToastQueue` keeps them. */
  toasts: ToastItem[]
  onDismiss: (id: string) => void
}) {
  const [isHovered, setIsHovered] = useState(false)
  const [hasFocus, setHasFocus] = useState(false)
  const isExpanded = isHovered || hasFocus
  const list = useRef<HTMLOListElement>(null)
  const refocus = useRef(false)
  const viaKeyboard = useRef(false)
  const announced = useRef(new Set<string>())
  const [announcement, setAnnouncement] = useState("")

  const onBlur = (event: FocusEvent<HTMLOListElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setHasFocus(false)
    }
  }

  // Newest first in the DOM, so the front toast is the first tab stop. A
  // leaving toast keeps its place while it fades and the rest close up behind
  // it at once, rather than waiting for it to go.
  const newestFirst = [...toasts].reverse()
  const staying = newestFirst.filter((toast) => !toast.isLeaving)

  // A toast removed from under the pointer or the focus sends no leave and no
  // blur, so the stack would stay fanned out and every countdown in it held.
  // Focus goes on to the next front toast's close, and both flags are
  // reconciled with where the pointer and the focus actually are.
  useEffect(() => {
    const root = list.current
    if (root === null) return
    if (refocus.current) {
      refocus.current = false
      root
        .querySelector<HTMLElement>("[data-front] .otari-toast-close")
        ?.focus()
    }
    if (hasFocus && !root.contains(document.activeElement)) setHasFocus(false)
    if (isHovered && staying.length === 0) setIsHovered(false)
  })

  // One region speaks for the stack. It mounts empty with the first toast and
  // takes its words a commit later, since a live region mounted together with
  // its text is often not read. Only a toast that was never newest before is
  // spoken, so one closing does not repeat the next.
  useEffect(() => {
    if (toasts.length === 0) setAnnouncement("")
    const ids = new Set(toasts.map((toast) => toast.id))
    for (const id of announced.current) {
      if (!ids.has(id)) announced.current.delete(id)
    }
    const newest = toasts.at(-1)
    if (newest === undefined || announced.current.has(newest.id)) return
    // Emptied first and filled a task later, so a toast worded like the one
    // before it still changes the region and is still read.
    setAnnouncement("")
    const words = newest.description
      ? `${newest.title}, ${newest.description}`
      : newest.title
    const timer = setTimeout(() => {
      announced.current.add(newest.id)
      setAnnouncement(words)
    }, 0)
    return () => clearTimeout(timer)
  }, [toasts])

  const dismiss = (id: string, item: HTMLElement | null) => {
    // A pointer press focuses the button it presses, so only a keyboard
    // dismissal hands focus on; otherwise the stack would stay held open.
    refocus.current =
      viaKeyboard.current && (item?.contains(document.activeElement) ?? false)
    onDismiss(id)
  }

  return (
    // The top-layer mark keeps the stack out of the `inert` a React Aria
    // dialog or popover puts on the rest of the page.
    <section
      aria-label={toasts.length > 0 ? "Notifications" : undefined}
      className="otari-toaster"
      data-react-aria-top-layer
    >
      {toasts.length > 0 && (
        <div role="status" aria-atomic="true" className="sr-only">
          {announcement}
        </div>
      )}
      <ol
        ref={list}
        className="otari-toaster-list"
        data-expanded={isExpanded || undefined}
        onPointerEnter={(event) => {
          if (event.pointerType === "mouse") setIsHovered(true)
        }}
        onPointerLeave={(event) => {
          if (event.pointerType === "mouse") setIsHovered(false)
        }}
        onPointerDown={() => {
          viaKeyboard.current = false
        }}
        // Capture, because a toast stops its own Escape from bubbling.
        onKeyDownCapture={() => {
          viaKeyboard.current = true
        }}
        onFocus={() => setHasFocus(true)}
        onBlur={onBlur}
      >
        {newestFirst.map((toast, position) => {
          const index = toast.isLeaving ? position : staying.indexOf(toast)
          const isFront = index === 0 && !toast.isLeaving
          const isHidden = index >= TOAST_VISIBLE_LIMIT
          // The one in flow, which sizes the stack: the front toast, or the
          // last one leaving, so the stack does not collapse under its exit.
          const isAnchor = isFront || (staying.length === 0 && position === 0)
          return (
            <li
              key={toast.id}
              className="otari-toaster-item"
              data-id={toast.id}
              data-index={index}
              data-front={isFront || undefined}
              data-anchor={isAnchor || undefined}
              data-hidden={isHidden || undefined}
              data-leaving={toast.isLeaving || undefined}
              inert={(!isFront && !isExpanded) || isHidden || toast.isLeaving}
              style={
                {
                  "--toast-index": index,
                  zIndex: TOAST_VISIBLE_LIMIT + 1 - index,
                } as CSSProperties
              }
            >
              <Toast
                title={toast.title}
                description={toast.description}
                actionLabel={toast.actionLabel}
                onAction={toast.onAction}
                durationMs={toast.durationMs}
                isPaused={isExpanded || isHidden || toast.isLeaving === true}
                onDismiss={() =>
                  dismiss(
                    toast.id,
                    list.current?.querySelector(`[data-id="${toast.id}"]`) ??
                      null,
                  )
                }
              />
            </li>
          )
        })}
      </ol>
    </section>
  )
}
