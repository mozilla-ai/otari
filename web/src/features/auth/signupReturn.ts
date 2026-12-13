/**
 * The page a visitor signed up to come back to, kept across the mail that
 * verifies their address.
 *
 * Signing up for an app approval starts on `/oauth/authorize?…`, and the
 * sign-up page cannot keep that in its own URL: the verification link opens in
 * a new tab from the mail client, which knows nothing of the tab that signed
 * up. So the page is remembered in this browser and read back once the address
 * is confirmed.
 *
 * `localStorage` rather than `sessionStorage` for exactly that reason, and the
 * only thing it ever holds is a page of this app: `resolveSignInReturnRoute`
 * refuses anything that is not a root-relative route, so a `//host`, a `/\host`
 * or a scheme is dropped before it can be stored or navigated to.
 *
 * A remembered page also carries the time it was saved, because an abandoned
 * sign-up must not steer a later, unrelated visit: past its lifetime it is
 * dropped, the next sign-up that names no page clears it, and the sign-in
 * screen clears it whenever it mounts, which is both "the person reached the
 * approval" and "the person is signing in to something else".
 */

import { routeParam, routePath } from "@/shared/helpers/appLocation"

import { resolveSignInReturnRoute } from "./publicAuthPaths"

const STORAGE_KEY = "otari.dashboard.signupReturnTo"

/**
 * How long a remembered page stays usable.
 *
 * Not the verification link's own clock: that lives for hours
 * (`email_verification_expiry_hours`, 48 by default), so this is how long a
 * sign-up counts as the one still being finished. Thirty minutes covers the
 * trip to an inbox and back, and bounds how long an abandoned one can outlive
 * the visit that started it.
 */
export const RETURN_TO_LIFETIME_MS = 30 * 60 * 1000

/** The `returnTo` a sign-up route carries, or null when it names none or an unsafe one. */
export function returnToFromRoute(route: string): string | null {
  if (routePath(route) !== "/signup") {
    return null
  }
  return safeReturnTo(routeParam(route, "returnTo") ?? "")
}

/**
 * A route checked against the open-redirect guard, or null for one that may not
 * be navigated to. The guard answers `/` both for the home page and for
 * everything it refused, and home is this module's "nothing remembered".
 */
function safeReturnTo(route: string): string | null {
  const safe = resolveSignInReturnRoute(route)
  return safe === "/" ? null : safe
}

/** The remembered page, if one is there, still valid and still safe. */
function read(now: number): string | null {
  let raw: string | null
  try {
    raw = window.localStorage.getItem(STORAGE_KEY)
  } catch {
    // Storage off: nothing was ever remembered.
    return null
  }
  if (raw === null) {
    return null
  }
  try {
    const stored = JSON.parse(raw) as { path?: unknown; savedAt?: unknown }
    const path =
      typeof stored.path === "string" ? safeReturnTo(stored.path) : null
    if (path === null || typeof stored.savedAt !== "number") {
      return null
    }
    if (now - stored.savedAt > RETURN_TO_LIFETIME_MS) {
      forgetReturnTo()
      return null
    }
    return path
  } catch {
    return null
  }
}

/**
 * Remember the page a sign-up route names, or forget whatever an earlier
 * sign-up left, when this one names none.
 *
 * Called when the page mounts rather than when the form is submitted, so the
 * value is saved even for a sign-up that is never sent. It stays for up to
 * RETURN_TO_LIFETIME_MS (30 minutes), or until the next visit to a sign-up
 * route replaces or clears it.
 */
export function rememberReturnTo(route: string, now = Date.now()): void {
  const path = returnToFromRoute(route)
  try {
    if (path === null) {
      window.localStorage.removeItem(STORAGE_KEY)
      return
    }
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ path, savedAt: now }),
    )
  } catch {
    // Storage off: the visitor reopens the approval link their terminal printed.
  }
}

/** The remembered page, or "" when none is usable. Never an unchecked value. */
export function readReturnTo(now = Date.now()): string {
  return read(now) ?? ""
}

export function forgetReturnTo(): void {
  try {
    window.localStorage.removeItem(STORAGE_KEY)
  } catch {
    // Nothing was stored.
  }
}
