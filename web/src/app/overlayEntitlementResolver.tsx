import type { ReactNode } from "react"

/**
 * The entitlement axis, resolved to `BASE_CAPABILITIES` in this build. An
 * overlay replaces this module (alias key `@/app/overlayEntitlementResolver`).
 *
 * Renders no provider: a provider shadows any above it, so rendering
 * `EntitlementProvider` with the base constant would override a superset
 * build's own. No `/entitlements` fetch either: this gateway mounts no such
 * route.
 *
 * A replacement should report `isLoading` rather than withhold its children,
 * which would blank the dashboard, and settle a failed resolve to an answer,
 * since the shell shows a pending state for as long as `isLoading` is set.
 */
export function EntitlementResolver({ children }: { children: ReactNode }) {
  return <>{children}</>
}
