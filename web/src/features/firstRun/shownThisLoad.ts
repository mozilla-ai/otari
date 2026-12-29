/**
 * Whether the first run was put on screen during this page load.
 *
 * The page replaces the whole shell while it is up, so what the shell latched at
 * its load (the update-check question's "had a provider", "had served a
 * request") is taken again when the shell comes back, by which time the first
 * run has changed both. A module variable outlives that remount and ends with
 * the load, which is the span the question has to stay away for.
 */
let shown = false

export function markFirstRunShown(): void {
  shown = true
}

export function wasFirstRunShownThisLoad(): boolean {
  return shown
}

/** For tests: a fresh load. */
export function resetFirstRunShown(): void {
  shown = false
}
