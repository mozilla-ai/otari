import { useState } from "react"

/**
 * A dialog's subject, held together with the workspace it was opened for. The
 * dialogs act on whichever workspace is selected, so when the selection moves
 * (a pick elsewhere, or a refresh that drops the workspace) the action closes
 * rather than landing on the new one.
 */
export function useWorkspaceAction<T>(
  workspaceId: string | undefined,
): [subject: T | undefined, open: (subject: T) => void, close: () => void] {
  const [held, setHeld] = useState<{ subject: T; workspaceId: string }>()
  if (held && held.workspaceId !== workspaceId) setHeld(undefined)
  const subject =
    held && held.workspaceId === workspaceId ? held.subject : undefined
  return [
    subject,
    (next) => {
      if (workspaceId !== undefined) setHeld({ subject: next, workspaceId })
    },
    () => setHeld(undefined),
  ]
}
