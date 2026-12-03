import type { ReactNode } from "react"

/**
 * A control at the foot of the sidebar, above the account band.
 *
 * Renders nothing in this build. A superset fills it with something the whole
 * rail should keep in reach, such as a way to upgrade. `isCollapsed` is the
 * 72px rail, where the replacement draws an icon-only form; `onNavigate`
 * closes the mobile drawer, so a replacement that navigates calls it.
 *
 * **Reached by its `@/app/nav/overlaySidebarFooterSlot` specifier and never
 * relatively**, which is the seam rule and not a style call;
 * `overlaySeams.test.ts` enforces it and web/AGENTS.md says why. That specifier
 * is the alias key an `OVERLAY_MODULE_OVERRIDES` entry has to match.
 */
export function SidebarFooterSlot(_props: {
  isCollapsed: boolean
  onNavigate: () => void
}): ReactNode {
  return null
}
