import type { ApiKey } from "@/client"
import { formatDate, formatDateTimeMinutes } from "@/shared/helpers/format"

const DAY_MS = 86_400_000

/**
 * What the deployment's `max_api_key_lifetime_days` lets a key's expiry be.
 * The gateway refuses any other expiry; the key forms say this one before a
 * save. `latest` and `limit` are ISO timestamps.
 */
export type ExpiryBound =
  /** The deployment sets no limit. */
  | { kind: "none" }
  /**
   * Required, and no later than `latest`: the key's creation plus the limit.
   * `createdAt` is "" for a new key.
   */
  | { kind: "limit"; days: number; latest: string; createdAt: string }
  /** The key already expires past its limit, at `latest`, and may only move earlier. */
  | { kind: "held"; days: number; latest: string }
  /** The key has no expiry. Any date may be set, and then move only earlier, or up to `limit`. */
  | { kind: "never"; days: number; limit: string }

/** The bound on a key made at `now`, under a limit of `days` (0 for none). */
export function newKeyExpiryBound(days: number, now: number): ExpiryBound {
  if (days <= 0) return { kind: "none" }
  return {
    kind: "limit",
    days,
    latest: new Date(now + days * DAY_MS).toISOString(),
    createdAt: "",
  }
}

/**
 * The bound on an edit to `key`, under a limit of `days` (0 for none): the
 * later of its creation plus the limit and the expiry it holds.
 */
export function keyExpiryBound(
  days: number,
  key: Pick<ApiKey, "created_at" | "expires_at">,
): ExpiryBound {
  if (days <= 0) return { kind: "none" }
  const limit = new Date(Date.parse(key.created_at) + days * DAY_MS)
  if (key.expires_at === null) {
    return { kind: "never", days, limit: limit.toISOString() }
  }
  if (Date.parse(key.expires_at) > limit.getTime()) {
    return { kind: "held", days, latest: key.expires_at }
  }
  return {
    kind: "limit",
    days,
    latest: limit.toISOString(),
    createdAt: key.created_at,
  }
}

/** What the Expires field says of `bound`, or "" where the deployment sets no limit. */
export function expiryBoundHint(bound: ExpiryBound, now: number): string {
  switch (bound.kind) {
    case "none":
      return ""
    case "limit": {
      const latest = formatDateTimeMinutes(bound.latest)
      return bound.createdAt
        ? `No later than ${latest}: this deployment lets a key live at most ${bound.days} days from its creation on ${formatDate(bound.createdAt)}.`
        : `Required, and no later than ${latest}: this deployment lets a key live at most ${bound.days} days.`
    }
    case "held":
      return `No later than ${formatDateTimeMinutes(bound.latest)}: this key already expires later than this deployment’s ${bound.days}-day limit allows, so its expiry can only move earlier.`
    case "never":
      return Date.parse(bound.limit) > now
        ? `Blank keeps no expiry. A date set here can then move only earlier, or up to ${formatDateTimeMinutes(bound.limit)}: this deployment lets a key live at most ${bound.days} days from its creation.`
        : `Blank keeps no expiry. A date set here can then only move earlier: this key is older than this deployment’s ${bound.days}-day limit.`
  }
}

/**
 * Why sending `sent` as the expiry breaks `bound`, or "" when it does not.
 * `stored` is the key's own expiry, which may always be sent back; a new key
 * has none to pass.
 */
export function expiryBoundError(
  bound: ExpiryBound,
  sent: string | null,
  stored?: string | null,
): string {
  if (bound.kind === "none" || bound.kind === "never") return ""
  if (stored !== undefined && sent === stored) return ""
  const latest = formatDateTimeMinutes(bound.latest)
  if (sent === null) return `This key needs an expiry no later than ${latest}.`
  return Date.parse(sent) > Date.parse(bound.latest)
    ? `Pick a time no later than ${latest}.`
    : ""
}

/**
 * What the setup guide says of the key it made, which expires at `expiresAt`
 * ("" for never), under a limit of `days` (0 for none).
 */
export function keyExpirySentence(expiresAt: string, days: number): string {
  if (!expiresAt) return ""
  const when = formatDateTimeMinutes(expiresAt)
  return days > 0
    ? `It expires on ${when}, as this deployment lets a key live at most ${days} days.`
    : `It expires on ${when}.`
}
