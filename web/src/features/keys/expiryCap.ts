/**
 * Whether the gateway stored an earlier expiry than the one sent for a key.
 *
 * A deployment's `max_api_key_lifetime_days` only ever moves an expiry
 * earlier: a later one back to the cap, and none to one at the cap. So a key
 * that comes back ending sooner than asked was capped.
 */
export function expiryWasCapped(
  sent: string | null,
  stored: string | null,
): boolean {
  if (stored === null) return false
  return sent === null || Date.parse(stored) < Date.parse(sent)
}

/** What the dashboard says when a key's expiry was capped. */
export const EXPIRY_CAPPED_NOTE =
  "This deployment limits how long a key may live"
