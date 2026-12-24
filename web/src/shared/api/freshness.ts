import type { Query } from "@tanstack/react-query"

/** Longer than the pause between pointing at a link and pressing it. */
const JUST_READ_MS = 5_000

/**
 * The client's default `refetchOnMount`: a page opened within seconds of its
 * data arriving, as one read on hover is, shows that answer rather than asking
 * for it twice. An answer a write has invalidated is always read again.
 */
export function refetchUnlessJustRead(
  query: Query<any, any, any, any>,
): boolean {
  return (
    query.state.isInvalidated ||
    Date.now() - query.state.dataUpdatedAt >= JUST_READ_MS
  )
}
