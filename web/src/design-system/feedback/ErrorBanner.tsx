import type { Ref } from "react"
import { errorMessage } from "./errorMessage"

/**
 * A failed request, said in the danger ink. `title` replaces the error's own
 * message where the page words it, `detail` says what to do about it, and
 * `ref` makes the banner focusable from script, for a step that takes the
 * reader to it.
 */
export function ErrorBanner({
  error,
  title,
  detail,
  ref,
}: {
  error: unknown
  title?: string
  detail?: string
  ref?: Ref<HTMLDivElement>
}) {
  if (!error) {
    return null
  }
  return (
    <div
      ref={ref}
      role="alert"
      tabIndex={ref ? -1 : undefined}
      className="flex flex-col gap-2 rounded-lg border border-danger bg-danger-subtle px-4 py-3 text-sm text-danger outline-none focus-visible:otari-focus-ring"
    >
      {detail ? (
        <>
          <p className="text-emphasis">{title || errorMessage(error)}</p>
          <p className="text-foreground">{detail}</p>
        </>
      ) : (
        title || errorMessage(error)
      )}
    </div>
  )
}
