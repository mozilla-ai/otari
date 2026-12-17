import {
  readRememberedChoice,
  rememberChoice,
} from "@/shared/helpers/rememberedChoice"
import type { DashboardSearch } from "@/shared/helpers/search"
import { findPreset } from "@/shared/helpers/timeRange"
import { type ObserveView, rangesFor } from "./observeSearch"

// The time range preset this browser last picked on Requests or Sessions. The
// two are tabs of one view that already carry a window between them, so they
// share one memory.
//
// Presets only. A custom window is two absolute dates, which are stale the next
// day; the preset is the habit worth keeping.

type RememberedView = Exclude<ObserveView, "usage">

const STORAGE_KEY = "otari.observe.range"

/** The last picked preset key if this view offers it, else undefined. */
export function readRememberedRange(view: RememberedView): string | undefined {
  return readRememberedChoice(
    STORAGE_KEY,
    (key) => findPreset(rangesFor(view).presets, key) !== undefined,
  )
}

/** Remember the preset the user switched to. Best-effort. */
export function rememberRange(key: string): void {
  rememberChoice(STORAGE_KEY, key)
}

/**
 * The search a view should be opened with so it lands on the remembered preset,
 * or undefined when the URL already names a window or nothing differs from the
 * default. Any `range`, `start_date` or `end_date` in the URL wins.
 */
export function searchWithRememberedRange(
  view: RememberedView,
  search: DashboardSearch,
): DashboardSearch | undefined {
  if (
    search.range !== undefined ||
    search.start_date !== undefined ||
    search.end_date !== undefined
  ) {
    return undefined
  }
  const key = readRememberedRange(view)
  if (!key || key === rangesFor(view).defaultKey) return undefined
  return { ...search, range: key }
}
