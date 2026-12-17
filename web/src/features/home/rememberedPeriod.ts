import { DEFAULT_PERIOD, isPeriodKey } from "@/features/spend/period"
import {
  readRememberedChoice,
  rememberChoice,
} from "@/shared/helpers/rememberedChoice"
import type { DashboardSearch } from "@/shared/helpers/search"

// The period this browser last picked on Activity, which the team and member
// views both offer.

const STORAGE_KEY = "otari.home.period"

/** The last picked period, or undefined when none is stored or valid. */
export function readRememberedPeriod(): string | undefined {
  return readRememberedChoice(STORAGE_KEY, isPeriodKey)
}

/** Remember the period the user switched to. Best-effort. */
export function rememberPeriod(period: string): void {
  rememberChoice(STORAGE_KEY, period)
}

/**
 * The search Activity should be opened with so it lands on the remembered
 * period, or undefined when the URL already names one or nothing differs from
 * the default. A `period` in the URL always wins.
 */
export function searchWithRememberedPeriod(
  search: DashboardSearch,
): DashboardSearch | undefined {
  if (search.period !== undefined) return undefined
  const period = readRememberedPeriod()
  if (!period || period === DEFAULT_PERIOD) return undefined
  return { ...search, period }
}
