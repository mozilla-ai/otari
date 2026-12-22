import type { ReactNode } from "react"

/**
 * Sections an edition adds to the Account settings page.
 *
 * Renders nothing in this build. A superset replaces this module at build time
 * with settings that are the person's own, such as where their data lives. It
 * is mounted after Access tokens and IP address and before Delete account,
 * which stays last. Each section is a `Section` from
 * `@/design-system/layout/Section`, styled as the sections around it.
 *
 * **Reached by its `@/features/account/overlayAccountSections` specifier and
 * never relatively**, which is the seam rule and not a style call;
 * `overlaySeams.test.ts` enforces it. That specifier is the alias key an
 * `OVERLAY_MODULE_OVERRIDES` entry has to match.
 */
export function AccountSections(): ReactNode {
  return null
}
