import type { ReactNode } from "react"
import type { Severity } from "@/design-system/metrics/SeverityMark"

/**
 * The figures an edition that holds the organization's money adds to an
 * owner's Home, such as a plan's usage and a prepaid balance. This build
 * holds no money, so it adds none and Home shows Failures in their place.
 *
 * A build that holds money replaces this module at build time and owns every
 * read and word its figures take. **Reached by its
 * `@/features/home/overlayHomeAccount` specifier and never relatively**:
 * `overlaySeams.test.ts` enforces the seam rule.
 */
export interface HomeAccountTile {
  label: string
  value: string
  severity?: Severity
  subline: string
  /** The graphic row: a meter, the tile's one action, or both. */
  graphic?: ReactNode
  /** When the money it holds is spent at the usual pace. Activity draws the day. */
  runsOutAt?: number
}

export interface HomeAccount {
  /** At most two figures, shown after Spent. Home fills a spare slot with Failures. */
  tiles: readonly HomeAccountTile[]
}

export const NO_HOME_ACCOUNT: HomeAccount = { tiles: [] }

export function useHomeAccount(): HomeAccount {
  return NO_HOME_ACCOUNT
}
