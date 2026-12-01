import { type ReactNode, useEffect, useRef, useState } from "react"
import { FiCheck, FiCopy, FiEye, FiEyeOff } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { copyToClipboard } from "@/design-system/helpers/clipboard"

const COPIED_MS = 2_000

const CODE =
  "text-mono-caption px-5 pt-5 pb-[1.375rem] leading-[1.3125rem] whitespace-pre-wrap [overflow-wrap:anywhere]"

/**
 * The one thing to copy: a dark code panel whose header names what it is,
 * offers a reveal while a real key is in it, and copies the text as it will
 * run, the key included, whether or not the key is shown.
 */
export function CommandPanel({
  label,
  shown,
  copied,
  isRevealed,
  onRevealChange,
  onCopied,
  footer,
  reserve,
  action,
}: {
  /** The header's left side: what the command is, or a switch between versions of it. */
  label: ReactNode
  /** The command as displayed, with the key concealed unless revealed. */
  shown: string
  /** What the copy writes; nothing while the key is still on its way. */
  copied: string | undefined
  /** Whether the key is shown, when the command carries a key that can be. */
  isRevealed?: boolean
  onRevealChange?: (isRevealed: boolean) => void
  onCopied: () => void
  /** A line under the command about the key it carries. */
  footer?: ReactNode
  /**
   * The other commands this panel can switch to, as displayed: it holds the
   * tallest one's height, so switching never moves what sits under it.
   */
  reserve?: readonly string[]
  /** The one thing to do in place of copying, while there is nothing to copy yet. */
  action?: ReactNode
}) {
  // Held against the text it was for, so a different command offers a fresh copy.
  const [mark, setMark] = useState<
    { state: "copied" | "again"; of: string } | undefined
  >(undefined)
  const state = mark !== undefined && mark.of === copied ? mark.state : "idle"
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])

  const copy = async () => {
    if (copied === undefined) return
    if (!(await copyToClipboard(copied))) return
    setMark({ state: "copied", of: copied })
    onCopied()
    clearTimeout(timer.current)
    timer.current = setTimeout(
      () => setMark((current) => current && { ...current, state: "again" }),
      COPIED_MS,
    )
  }

  return (
    <div className="border-code-border bg-code-surface text-code-foreground flex w-full min-w-0 flex-col border md:w-[40rem]">
      <div className="border-code-border bg-code-control flex min-h-12 items-center justify-between gap-3 border-b pr-2 pl-4">
        <div className="text-caption text-code-foreground/75 min-w-0">
          {label}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {onRevealChange ? (
            <Button
              variant="ghost"
              isIconOnly
              aria-label={isRevealed ? "Hide the key" : "Show the key"}
              onPress={() => onRevealChange(!isRevealed)}
              className="text-code-foreground/75 hover:text-code-foreground min-h-11 min-w-11 md:min-h-8 md:min-w-8"
            >
              {isRevealed ? <FiEyeOff size={14} /> : <FiEye size={14} />}
            </Button>
          ) : null}
          {action ??
            (state === "idle" ? (
              <Button
                variant="primary"
                size="sm"
                isDisabled={copied === undefined}
                onPress={() => void copy()}
              >
                <FiCopy size={14} aria-hidden />
                Copy command
              </Button>
            ) : (
              <Button
                variant="ghost"
                size="sm"
                onPress={() => void copy()}
                className="border-code-border text-code-foreground hover:bg-code-surface border"
              >
                {state === "copied" ? (
                  <FiCheck size={14} aria-hidden />
                ) : (
                  <FiCopy size={14} aria-hidden />
                )}
                {state === "copied" ? "Copied" : "Copy again"}
              </Button>
            ))}
        </div>
      </div>
      {/* Every command shares one grid cell, so the panel keeps the tallest
          one's height; only the shown one is visible, in a region named for
          what it holds so it reads as one unit. */}
      <div className="grid">
        {reserve?.map((text) => (
          <pre
            key={text}
            aria-hidden
            className={`${CODE} invisible [grid-area:1/1]`}
          >
            {text}
          </pre>
        ))}
        <section aria-label="Command" className="[grid-area:1/1]">
          <pre className={CODE}>{shown}</pre>
        </section>
      </div>
      {footer}
    </div>
  )
}
