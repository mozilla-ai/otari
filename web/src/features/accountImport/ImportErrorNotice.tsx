import type { RefObject } from "react"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { describeImportError, type ImportPhase } from "./importErrors"

/**
 * A refused import call, in the import's own words. `noticeRef` makes the
 * notice focusable from script, for a step that takes the reader to it.
 */
export function ImportErrorNotice({
  error,
  phase = "read",
  noticeRef,
}: {
  error: unknown
  phase?: ImportPhase
  noticeRef?: RefObject<HTMLDivElement | null>
}) {
  if (!error) return null
  const copy = describeImportError(error, phase)
  return (
    <ErrorBanner
      error={error}
      title={copy.title}
      detail={copy.detail}
      ref={noticeRef}
    />
  )
}
