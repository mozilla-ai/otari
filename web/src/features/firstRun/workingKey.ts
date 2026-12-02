/**
 * The caller's own API key that already works in a workspace, so onboarding can
 * point at it instead of minting another.
 *
 * Read from the member surface (`/organizations/me/keys`) for everyone,
 * operators included: only the caller's own keys are theirs to have exported.
 * An owner or admin is also listed the organization's service keys there, which
 * are nobody's own and are left out.
 */

import type { ApiKey } from "@/client"
import { keyState } from "@/features/keys/keyList"
import { useOwnKeys } from "@/shared/api/apiKeys"

/** Shown where a secret would be, when a working key is reused instead. */
export function workingKeyLine(keySuffix: string): string {
  return `Your key already works, the one ending ••${keySuffix}.`
}

export function pickWorkingKey(
  keys: readonly ApiKey[],
  now: number,
  mustAcceptAnyUser = false,
): ApiKey | undefined {
  return keys.find(
    (key) =>
      !key.is_service_key &&
      !key.is_organization_service_key &&
      Boolean(key.key_suffix) &&
      // The gateway refuses a model call from a key without this scope, and an
      // empty allow-list denies every model.
      key.scopes.includes("inference:run") &&
      key.allowed_models?.length !== 0 &&
      // A coding tool that sends a `user` of its own is refused by a key left
      // on the deployment default, so only an explicit false works for it.
      (!mustAcceptAnyUser || key.reject_user_mismatch === false) &&
      keyState(key, now) === "active",
  )
}

/**
 * The newest working key the caller owns in `workspaceId`. Settled once the
 * read answers; a failed read settles with no key, so the caller falls back to
 * minting as it would with none.
 */
export function useWorkingOwnKey(
  workspaceId: string | undefined,
  enabled: boolean,
  mustAcceptAnyUser = false,
) {
  const query = useOwnKeys(workspaceId, enabled)
  return {
    key: query.data
      ? pickWorkingKey(query.data, Date.now(), mustAcceptAnyUser)
      : undefined,
    isSettled: !enabled || workspaceId === undefined || !query.isPending,
  }
}
