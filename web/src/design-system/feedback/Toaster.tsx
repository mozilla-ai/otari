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

  const dismiss = (id: string, item: HTMLElement | null) => {
    refocus.current = item?.contains(document.activeElement) ?? false
    onDismiss(id)
  }

  return (
    <section aria-label="Notifications" className="otari-toaster">
      <ol
        ref={list}
        className="otari-toaster-list"
        data-expanded={isExpanded || undefined}
        onMouseEnter={() => setIsHovered(true)}
        onMouseLeave={() => setIsHovered(false)}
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
