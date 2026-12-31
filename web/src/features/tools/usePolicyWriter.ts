import { useQueryClient } from "@tanstack/react-query"

/**
 * Serialized writes for a policy that is stored as one row.
 *
 * The PUT replaces the whole row, so a body built from an old read undoes what
 * another save stored since. The query client keeps the turns, so they outlive
 * the card.
 */
export function usePolicyWriter<Body, Stored>({
  row,
  read,
  toBody,
  put,
}: {
  /** Names the stored row. Saves under the same name take turns. */
  row: string
  read: () => Promise<Stored>
  /**
   * The writable half of the stored row. Explicit rather than a spread: a
   * stored policy also carries `workspace_id`, `configured`, the server's own
   * `allowed_images` and `available_tools` and two timestamps, none of which
   * belongs in a PUT body.
   */
  toBody: (stored: Stored) => Body
  put: (body: Body) => Promise<unknown>
}) {
  const queryClient = useQueryClient()

  /** Sends one change, through `send` when it may be something other than the PUT. */
  return (
    patch: Partial<Body>,
    send: (body: Body, stored: Stored) => Promise<unknown> = put,
  ): Promise<unknown> =>
    queryClient
      .getMutationCache()
      .build(queryClient, {
        scope: { id: row },
        mutationFn: async () => {
          const stored = await read()
          return send({ ...toBody(stored), ...patch }, stored)
        },
      })
      .execute(undefined)
}
