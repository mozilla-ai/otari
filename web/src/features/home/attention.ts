/**
 * Shared helpers for Home's read state and 24-hour failure threshold.
 */

import type { ReadState } from "@/features/spend/useSpend"

const MIN_FAILURES = 5
const MIN_FAILURE_RATE = 0.02
const URGENT_FAILURE_RATE = 0.1
const URGENT_FAILURE_REQUESTS = 20

/** The error classes a failure count includes (excludes caller 4xx). */
const COUNTED_ERROR_CLASSES: readonly string[] = [
  "pricing",
  "rate_limit",
  "provider_error",
  "unknown",
]

export type AttentionState = ReadState

/** Whether a source is still being read, and a sentence for each that failed. */
export function readsOf<Source extends string>(
  states: Record<Source, AttentionState>,
  names: Record<Source, string>,
): { isLoading: boolean; notChecked: string[] } {
  const sources = Object.keys(states) as Source[]
  return {
    isLoading: sources.some((source) => states[source] === "loading"),
    notChecked: sources
      .filter((source) => states[source] === "failed")
      .map(
        (source) =>
          `${names[source]} could not be checked, so this list may be incomplete.`,
      ),
  }
}

export interface AttentionInput {
  day: {
    requests: number
    errors: readonly { errorClass: string; requests: number }[]
  }
}

/**
 * The last 24 hours' failures, when they are past the thresholds; undefined below them.
 */
export function countedFailures(
  day: AttentionInput["day"],
): { failed: number; rate: number; isUrgent: boolean } | undefined {
  const { requests, errors } = day
  const failed = errors
    .filter((row) => COUNTED_ERROR_CLASSES.includes(row.errorClass))
    .reduce((sum, row) => sum + row.requests, 0)
  if (requests <= 0 || failed < MIN_FAILURES) return undefined
  const rate = failed / requests
  if (rate < MIN_FAILURE_RATE) return undefined
  return {
    failed,
    rate,
    isUrgent:
      rate >= URGENT_FAILURE_RATE && requests >= URGENT_FAILURE_REQUESTS,
  }
}
