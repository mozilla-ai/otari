import {
  type CSSProperties,
  type FocusEvent,
  type KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react"
import { Button as AriaButton } from "react-aria-components"
import { FiX } from "react-icons/fi"

/** How long a toast stays up when its caller names no duration. */
export const TOAST_DEFAULT_DURATION_MS = 5000

/**
 * Calls `onExpire` once `durationMs` of running time has passed.
 *
 * Running time, not wall time: while `isRunning` is false the clock holds what
 * is left and resumes from there, which is what keeps it in step with the
 * countdown stroke, whose CSS animation pauses on the same flag. `0` never expires.
 */
function useCountdown(
  durationMs: number,
  isRunning: boolean,
  onExpire: () => void,
) {
  const remaining = useRef(durationMs)
  const latest = useRef(onExpire)
  useEffect(() => {
    latest.current = onExpire
  })
  useEffect(() => {
    if (durationMs <= 0 || !isRunning) return
    const startedAt = Date.now()
    const timer = setTimeout(() => latest.current(), remaining.current)
    return () => {
      clearTimeout(timer)
      remaining.current = Math.max(
        0,
        remaining.current - (Date.now() - startedAt),
      )
    }
  }, [durationMs, isRunning])
}

export function Toast({
  title,
  description,
  actionLabel,
  onAction,
  onDismiss,
  durationMs = TOAST_DEFAULT_DURATION_MS,
  isPaused = false,
}: {
  title: string
  description?: string
  /** The one control, drawn as the toast's full-height right edge. */
  actionLabel?: string
  /** Runs before the toast dismisses itself: an action is the last word. */
  onAction?: () => void
  onDismiss: () => void
  /** Running time before it dismisses itself; `0` keeps it up and drops the countdown. */
  durationMs?: number
  /** Held by the caller, as a stack does while it is hovered. */
  isPaused?: boolean
}) {
  const [isHovered, setIsHovered] = useState(false)
  const [hasFocus, setHasFocus] = useState(false)
  const paused = isPaused || isHovered || hasFocus
  useCountdown(durationMs, !paused, onDismiss)

  const onBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setHasFocus(false)
    }
  }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "Escape") return
    event.stopPropagation()
    onDismiss()
  }
  const hasAction = actionLabel !== undefined && onAction !== undefined

  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: hover and focus only pause the countdown; the controls inside are the interactive elements
    <div
      className="otari-toast"
      data-paused={paused || undefined}
      style={{ "--toast-duration": `${durationMs}ms` } as CSSProperties}
      onPointerEnter={(event) => {
        if (event.pointerType === "mouse") setIsHovered(true)
      }}
      onPointerLeave={(event) => {
        if (event.pointerType === "mouse") setIsHovered(false)
      }}
      onFocus={() => setHasFocus(true)}
      onBlur={onBlur}
      onKeyDown={onKeyDown}
    >
      <div className="otari-toast-surface">
        <div className="otari-toast-body flex min-w-0 flex-1 flex-col gap-0.5">
          <p className="truncate">{title}</p>
          {description !== undefined && description !== "" && (
            <p className="text-caption text-subtle truncate">{description}</p>
          )}
        </div>
        {hasAction && (
          <AriaButton
            className="otari-toast-action"
            onPress={() => {
              onAction()
              onDismiss()
            }}
          >
            {actionLabel}
          </AriaButton>
        )}
      </div>
      <AriaButton
        className="otari-toast-close pointer-coarse:before:absolute pointer-coarse:before:-inset-2"
        aria-label="Dismiss notification"
        onPress={onDismiss}
      >
        {durationMs > 0 && (
          <svg
            className="otari-toast-ring"
            viewBox="0 0 30 30"
            aria-hidden="true"
            data-testid="toast-timer"
          >
            {/* The square's edge, starting mid-top and running clockwise. */}
            <path
              className="otari-toast-ring-progress"
              d="M15 2H28V28H2V2Z"
              pathLength={1}
            />
          </svg>
        )}
        <FiX aria-hidden="true" className="size-3.5" />
      </AriaButton>
    </div>
  )
}
