import type { FormEvent, KeyboardEvent } from "react"
import { FiArrowUp, FiSquare } from "react-icons/fi"

import { IconButton } from "@/design-system/actions/IconButton"

/**
 * Where a message to the agent is written. One turn runs at a time, so while
 * one does the composer offers to interrupt it instead of sending.
 */
export function SessionComposer({
  draft,
  onDraftChange,
  onSend,
  onInterrupt,
  canSend,
  isTurnRunning,
  canInterrupt,
  hint,
}: {
  draft: string
  onDraftChange: (value: string) => void
  onSend: () => void
  onInterrupt: () => void
  canSend: boolean
  isTurnRunning: boolean
  canInterrupt: boolean
  /** Why nothing can be sent right now, when that is so. */
  hint?: string
}) {
  const hasText = draft.trim().length > 0
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (canSend && hasText) onSend()
  }
  const keyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      submit(event)
    }
  }

  return (
    <form onSubmit={submit} className="sticky bottom-0 bg-background pt-2 pb-4">
      <div className="otari-composer flex items-end gap-2 rounded-lg px-3 py-2 has-[textarea:focus-visible]:otari-focus-ring">
        <textarea
          aria-label="Message"
          value={draft}
          onChange={(event) => onDraftChange(event.target.value)}
          onKeyDown={keyDown}
          placeholder={hint ?? "Message the agent"}
          rows={1}
          className="max-h-48 min-h-11 w-full resize-none bg-transparent py-2 text-base text-foreground placeholder:text-subtle focus:outline-none [field-sizing:content]"
        />
        {isTurnRunning ? (
          <IconButton
            key="interrupt"
            label="Interrupt"
            size="sm"
            isIconOnly
            isDisabled={!canInterrupt}
            onPress={onInterrupt}
          >
            <FiSquare aria-hidden className="size-4" />
          </IconButton>
        ) : (
          <IconButton
            key="send"
            label="Send"
            type="submit"
            variant="primary"
            size="sm"
            isIconOnly
            isDisabled={!canSend || !hasText}
          >
            <FiArrowUp aria-hidden className="size-4" />
          </IconButton>
        )}
      </div>
    </form>
  )
}
