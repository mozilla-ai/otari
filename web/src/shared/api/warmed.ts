import type { Query } from "@tanstack/react-query"

/** Longer than the pause between pointing at a link and pressing it. */
const WARM_MS = 5_000

type AnyQuery = Query<any, any, any, any>

const warmedAt = new WeakMap<AnyQuery, number>()

/** The `refetchOnMount` of the observers that read a page ahead of its click. */
export const readsAhead = () => false

/** Whether an enabled observer other than a read-ahead one holds a query. */
export function isReadOnScreen(query: AnyQuery): boolean {
  return query.observers.some(({ options }) => {
    const { enabled } = options
    return (
      options.refetchOnMount !== readsAhead &&
      (typeof enabled === "function" ? enabled(query) : enabled) !== false
    )
  })
}

/** Records a query read for a page nobody has opened yet. */
export function markWarmed(query: AnyQuery) {
  warmedAt.set(query, Date.now())
}

/** Whether opening a page reads again: not what was warmed for it just now. */
export function refetchUnlessWarmed(query: AnyQuery): boolean {
  return (
    query.state.isInvalidated ||
    Date.now() - (warmedAt.get(query) ?? 0) >= WARM_MS
  )
}
