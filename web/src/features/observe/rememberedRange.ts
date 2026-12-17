import type { DashboardSearch } from "@/shared/helpers/search"
import { findPreset } from "@/shared/helpers/timeRange"
import { type ObserveView, rangesFor } from "./observeSearch"

// The time range preset this browser last picked, per view. A range is where
// this tab left off, so it is browser storage, and every access is best-effort:
// without it a view opens on its own default.
//
// Presets only. A custom window is two absolute dates, which are stale the next
// day; the preset is the habit worth keeping.

type RememberedView = Exclude<ObserveView, "usage">

const KEY_PREFIX = "otari.observe.range."

const storageKey = (view: RememberedView) => `${KEY_PREFIX}${view}`

/** The view's last picked preset key, or undefined when none is stored or valid. */
export function readRememberedRange(view: RememberedView): string | undefined {
  try {
    const key = window.localStorage.getItem(storageKey(view))
    return key && findPreset(rangesFor(view).presets, key) ? key : undefined
  } catch {
    // A private window or a blocked-storage policy throws.
    return undefined
  }
}

/** Remember the preset the view was last switched to. Best-effort. */
export function rememberRange(view: RememberedView, key: string): void {
  try {
    window.localStorage.setItem(storageKey(view), key)
  } catch {
    // Quota or a blocked policy: the next visit opens on the default.
  }
}

/**
 * The search a view should be opened with so it lands on its remembered preset,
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
