import { useQueryClient } from "@tanstack/react-query"

/**
 * Serialized writes for a policy that is stored as one row.
 *
 * Both workspace groups PUT the whole policy, so one field's save carries every
 * other field with it. Two saves can be in flight at once, and somebody else can
 * have saved since the page was opened. So saves to one row take turns, and each
 * reads the row again before it builds its body. The turns are kept by the query
 * client, not the card, so they hold when the card is left and opened again.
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
