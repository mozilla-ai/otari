/** What a row cost and sent in one workspace. */
interface WorkspaceUse {
  cost: number
  requests: number
}

/**
 * The workspace a row spent the most in, from each candidate's use, where
 * `undefined` is a read that failed. Requests settle equal costs, as when every
 * model was free, then the order given. With none answered there is no answer,
 * so the caller stays in the workspace it is in.
 */
export function busiestWorkspace(
  candidates: readonly string[],
  uses: readonly (WorkspaceUse | undefined)[],
): string | undefined {
  let best: ({ id: string } & WorkspaceUse) | undefined
  candidates.forEach((id, index) => {
    const use = uses[index]
    if (!use) return
    if (
      !best ||
      use.cost > best.cost ||
      (use.cost === best.cost && use.requests > best.requests)
    ) {
      best = { id, ...use }
    }
  })
  return best?.id
}
