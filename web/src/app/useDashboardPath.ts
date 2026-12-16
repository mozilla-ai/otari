import { useRouterState } from "@tanstack/react-router"

/** A missing path has no dashboard destination, even under a known prefix. */
export function useDashboardPath() {
  return useRouterState({
    select: (state) =>
      state.matches.at(-1)?.routeId === "/$" ? "" : state.location.pathname,
  })
}
