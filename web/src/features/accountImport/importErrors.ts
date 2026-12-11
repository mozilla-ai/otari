// What a refused import call says to the operator, by the gateway's error code
// first and its status second. A 5xx carries no code (the gateway renders a
// generic body), so an unreachable OpenRouter is read off the 502 itself, and
// only where nothing was written. An apply writes its keys last, so its own 5xx
// created none; a timeout may have come from a proxy that gave up while the
// apply kept running, so it may have.

import { errorMessage } from "@/design-system/feedback/errorMessage"
import { ApiError } from "@/shared/api/client"

type ImportErrorKind =
  | "key_rejected"
  | "rate_limited"
  | "unreachable"
  | "plan_expired"
  | "already_applied"
  | "conflict"
  | "selection_invalid"
  | "fallback_key_invalid"
  | "forbidden"
  | "apply_unconfirmed"
  | "apply_failed"
  | "other"

interface ImportErrorCopy {
  kind: ImportErrorKind
  title: string
  detail: string
}

/** The detail the gateway wrote, where it wrote one for a person to read. */
function serverDetail(error: ApiError): string {
  return error.message && error.status < 500 ? error.message : ""
}

/** OpenRouter's 429, after the one automatic retry has been spent too. */
const RATE_LIMITED: ImportErrorCopy = {
  kind: "rate_limited",
  title: "OpenRouter is busy and asked us to slow down.",
  detail: "Wait a minute, then try again.",
}

/** Which call failed: reading (plan, key check) writes nothing; applying does. */
export type ImportPhase = "read" | "apply"

export function describeImportError(
  error: unknown,
  phase: ImportPhase = "read",
): ImportErrorCopy {
  if (phase === "apply") {
    // A timeout or a lost connection may have come after the apply committed.
    if (
      !(error instanceof ApiError) ||
      error.status === 504 ||
      error.status === 0
    ) {
      return {
        kind: "apply_unconfirmed",
        title: "The import may have finished.",
        detail:
          "Otari didn't answer in time. Scan again to see what was imported. A key under Already in Otari whose secret you didn't see can be rotated from API keys.",
      }
    }
    // The gateway's own failure: keys and budgets commit last, so none exist.
    if (error.status >= 500) {
      return {
        kind: "apply_failed",
        title: "The import didn't finish.",
        detail:
          "No Otari key or budget was created. Provider keys it already tested stay stored. Try again.",
      }
    }
  }
  if (!(error instanceof ApiError)) {
    return { kind: "other", title: errorMessage(error), detail: "" }
  }
  switch (error.code) {
    case "import_source_key_rejected":
      return {
        kind: "key_rejected",
        title: "OpenRouter didn't recognize this key.",
        detail:
          "Check that you copied all of it, and that it hasn't been deleted at OpenRouter.",
      }
    case "import_source_rate_limited":
      return RATE_LIMITED
    case "import_plan_not_found":
      return {
        kind: "plan_expired",
        title: "This review is out of date.",
        detail: "Nothing was created.",
      }
    case "import_already_applied":
      return {
        kind: "already_applied",
        title: "This import was already applied.",
        detail: "Scan again to see what is left to move.",
      }
    case "import_conflict":
      return {
        kind: "conflict",
        title: "Another import created some of these first.",
        detail: "Scan again to see what is left to move.",
      }
    case "import_selection_invalid":
      return {
        kind: "selection_invalid",
        title: "Some of what you selected can't be imported that way.",
        detail: serverDetail(error),
      }
    case "import_fallback_key_invalid":
      return {
        kind: "fallback_key_invalid",
        title: "That key can't be used for the OpenRouter fallback.",
        detail: serverDetail(error),
      }
  }
  if (error.status === 429) {
    return RATE_LIMITED
  }
  if (error.status === 502 || error.status === 504) {
    return {
      kind: "unreachable",
      title: "Couldn't reach OpenRouter.",
      detail: "Nothing was read or changed. Try again in a moment.",
    }
  }
  if (error.status === 403) {
    return {
      kind: "forbidden",
      title: "Only an owner or admin of this Otari organization can import.",
      detail:
        "You also need to be able to manage the workspace the keys go into.",
    }
  }
  return { kind: "other", title: errorMessage(error), detail: "" }
}

/**
 * Whether an apply refusal is about the review itself, so pressing the button
 * again can only fail the same way: the review is gone, applied, or superseded,
 * and the way on is to scan again.
 */
export function needsRescan(error: unknown): boolean {
  if (!error) return false
  const { kind } = describeImportError(error, "apply")
  return (
    kind === "plan_expired" ||
    kind === "already_applied" ||
    kind === "conflict" ||
    kind === "apply_unconfirmed"
  )
}
