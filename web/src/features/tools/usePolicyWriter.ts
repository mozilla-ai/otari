import { useRef, useState } from "react"

/**
 * Serialized writes for a policy that is stored as one row.
 *
 * Both workspace groups PUT the whole policy, so a row's save has to carry the
 * other rows with it. Autosave is what makes that dangerous: each control has
 * its own save state by design, so two rows can be in flight at once, and a
 * body built from the last value the *query* returned would still hold the
 * pre-first-write state. Leaving one field and immediately editing another
 * reverted the first.
 *
 * So commits are chained rather than fired in parallel, and each body is built
 * when its turn comes, from the row in the query cache: the write it follows
 * has already put its own answer there, and a read that landed in between
 * carries somebody else's change. A failed write does not poison the chain: the
 * next commit still runs, from the last base known good.
 */
export function usePolicyWriter<Body, Stored>({
  readRow,
  resetKey,
  toBody,
  put,
}: {
  /** The row as the query cache holds it now, or undefined before the first read. */
  readRow: () => Stored | undefined
  /** Changing it drops the queue, for when the row is a different one. */
  resetKey: string
  /**
   * The writable half of the stored row. Explicit rather than a spread: a
   * stored policy also carries `workspace_id`, `configured`, the server's own
   * `allowed_images` and `available_tools` and two timestamps, none of which
   * belongs in a PUT body.
   */
  toBody: (stored: Stored) => Body
  put: (body: Body) => Promise<unknown>
}) {
  const queue = useRef<Promise<unknown>>(Promise.resolve())
  // Which row the queue belongs to.
  const era = useRef(0)
  const [seenKey, setSeenKey] = useState(resetKey)

  if (resetKey !== seenKey) {
    setSeenKey(resetKey)
    era.current += 1
    // A commit for the new row must not queue behind the old row's write. The
    // cost is that the queue stops being a single serialization point across a
    // reset: a callback already pending on the old promise still runs, beside
    // the new row's chain. The `startedIn` bail-out in `commit` is what carries
    // that weight.
    queue.current = Promise.resolve()
  }

  /** Sends one change, through `send` when it may be something other than the PUT. */
  const commit = (
    patch: Partial<Body>,
    send: (body: Body, stored: Stored) => Promise<unknown> = put,
  ) => {
    const startedIn = era.current
    const run = queue.current.then(async () => {
      // Superseded before it got its turn: by now this runs beside the new
      // row's chain. Resolves rather than rejects, since the operator navigated
      // away, which is not a failed save.
      if (startedIn !== era.current) return
      const stored = readRow()
      if (stored === undefined) {
        throw new Error(
          "The policy has not been read yet, so nothing can be saved.",
        )
      }
      await send({ ...toBody(stored), ...patch }, stored)
    })
    queue.current = run.catch(() => undefined)
    return run
  }

  return commit
}
