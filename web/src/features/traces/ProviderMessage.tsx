import { useId, useState } from "react"
import { FiChevronRight } from "react-icons/fi"

import { htmlPageTitle } from "./failure"

// The provider's own text, behind a disclosure. It is a third party's words, so
// it is labelled as such and only ever rendered as text, never as a link.
export function ProviderMessage({
  source,
  message,
  isOpen: isOpenInitially,
}: {
  /** Null when Otari refused the request, so the message is its own. */
  source: string | null
  message: string
  isOpen: boolean
}) {
  const [isOpen, setOpen] = useState(isOpenInitially)
  const [isMarkupOpen, setMarkupOpen] = useState(false)
  const bodyId = useId()
  const title = message ? htmlPageTitle(message) : null
  return (
    <div className="flex flex-col gap-1.5">
      <button
        type="button"
        aria-expanded={isOpen}
        aria-controls={bodyId}
        onClick={() => setOpen((open) => !open)}
        className="-mx-1 flex min-h-10 items-center gap-1 self-start rounded px-1 text-overline outline-none hover:text-foreground focus-visible:otari-focus-ring pointer-coarse:min-h-11"
      >
        <FiChevronRight
          aria-hidden="true"
          className={`size-3.5 shrink-0 transition-transform duration-150 motion-reduce:transition-none ${isOpen ? "rotate-90" : ""}`}
        />
        {source === null
          ? "Message the agent received"
          : `Message from ${source}`}
      </button>
      {isOpen ? (
        <div id={bodyId} className="flex flex-col gap-1.5">
          {source === null ? null : (
            <span className="text-caption text-subtle">
              {source}'s text, unverified
            </span>
          )}
          {!message ? (
            <p className="text-caption">No message recorded.</p>
          ) : title !== null ? (
            <>
              <p className="text-caption">
                An HTML error page from {source ?? "Otari"}
                {title ? `: ${title}` : ""}.
              </p>
              <button
                type="button"
                aria-expanded={isMarkupOpen}
                onClick={() => setMarkupOpen((open) => !open)}
                className="min-h-10 self-start rounded text-caption underline outline-none focus-visible:otari-focus-ring pointer-coarse:min-h-11"
              >
                {isMarkupOpen
                  ? "Hide the page's markup"
                  : "Show the page's markup"}
              </button>
              {isMarkupOpen ? <MessageText message={message} /> : null}
            </>
          ) : (
            <MessageText message={message} />
          )}
        </div>
      ) : null}
    </div>
  )
}

function MessageText({ message }: { message: string }) {
  return (
    <pre className="max-h-48 overflow-auto rounded-lg border border-border bg-surface-alt p-3 text-mono-caption whitespace-pre-wrap break-words">
      {message}
    </pre>
  )
}
