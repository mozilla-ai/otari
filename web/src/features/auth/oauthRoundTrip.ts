import { type OAuthStartResult, startOAuthSignIn } from "@/shared/api/client"
import { routeWithoutFragment } from "@/shared/helpers/appLocation"

import { resolveSignInReturnRoute } from "./publicAuthPaths"

/**
 * Where the CSRF `state` waits while the browser is away at the provider.
 *
 * `sessionStorage` and not `localStorage`: the value is scoped to the tab that
 * started the flow and dies with it, so a stale state cannot outlive the tab or
 * be read by a second one. The gateway checks the state again against its own
 * record and the HttpOnly flow cookie (`src/gateway/api/routes/_flow_cookies.py`);
 * this copy is what binds a callback to the tab that started it.
 */
const STATE_KEY = "otari.oauth.state"

/**
 * Set beside the state when the person accepted the published terms before
 * leaving, which a sign-in that creates their account has to carry back.
 */
const TERMS_KEY = "otari.oauth.terms-accepted"
/** Set when the person checked the IP consent box before leaving. */
const IP_CONSENT_KEY = "otari.oauth.ip-consent"

/**
 * The route to land on once the sign-in succeeds, so a link into the dashboard
 * that ended on the sign-in screen still opens after the provider's round trip.
 */
const RETURN_KEY = "otari.oauth.return-route"

interface RoundTripOptions {
  termsAccepted?: boolean
  ipConsent?: boolean
  /** Home unless the page starting the round trip stands in for another. */
  returnRoute?: string
}

/** Remember the state, the terms acceptance and the page to return to, for the round trip about to start. */
export function rememberOAuthState(
  state: string,
  {
    termsAccepted = false,
    ipConsent = false,
    returnRoute = "/",
  }: RoundTripOptions = {},
): void {
  // A single-use CSRF nonce rather than a credential: it authorizes nothing on
  // its own, since the exchange also needs the provider's code and the flow cookie.
  // codeql[js/clear-text-storage-of-sensitive-data]
  window.sessionStorage.setItem(STATE_KEY, state)
  if (termsAccepted) {
    window.sessionStorage.setItem(TERMS_KEY, "true")
  } else {
    window.sessionStorage.removeItem(TERMS_KEY)
  }
  if (ipConsent) {
    window.sessionStorage.setItem(IP_CONSENT_KEY, "true")
  } else {
    window.sessionStorage.removeItem(IP_CONSENT_KEY)
  }
  window.sessionStorage.removeItem(RETURN_KEY)
  try {
    // A page's path and query, never its fragment, which is where a link's
    // secret rides: what is kept here names a page and authorizes nothing.
    // codeql[js/clear-text-storage-of-sensitive-data]
    window.sessionStorage.setItem(RETURN_KEY, routeWithoutFragment(returnRoute))
  } catch {
    // Storage full: the sign-in still starts, and lands on the home page.
  }
}

/** Take what was remembered, clearing it so one value answers one callback. */
export function takeOAuthState(): {
  state: string
  termsAccepted: boolean
  ipConsent: boolean
} {
  const state = window.sessionStorage.getItem(STATE_KEY) ?? ""
  const termsAccepted = window.sessionStorage.getItem(TERMS_KEY) === "true"
  const ipConsent = window.sessionStorage.getItem(IP_CONSENT_KEY) === "true"
  window.sessionStorage.removeItem(STATE_KEY)
  window.sessionStorage.removeItem(TERMS_KEY)
  window.sessionStorage.removeItem(IP_CONSENT_KEY)
  return { state, termsAccepted, ipConsent }
}

/**
 * Take the page to return to, cleared with the state whatever the outcome, and
 * checked on the way out: storage is not a source to navigate on unchecked.
 */
export function takeOAuthReturnRoute(): string {
  const stored = window.sessionStorage.getItem(RETURN_KEY) ?? ""
  window.sessionStorage.removeItem(RETURN_KEY)
  return resolveSignInReturnRoute(stored)
}

/**
 * Start an OAuth round trip: ask the gateway for the consent screen, remember
 * what the callback needs, and leave.
 *
 * Returns the gateway's refusal when it will not start one; otherwise the tab
 * is already navigating to the provider. `window.location.assign` rather than a
 * router navigation, because the destination is the provider's own origin.
 */
export async function leaveForOAuthProvider(
  provider: string,
  options: RoundTripOptions = {},
): Promise<OAuthStartResult> {
  const started = await startOAuthSignIn(provider)
  if (started.isOk) {
    rememberOAuthState(started.state, options)
    window.location.assign(started.authorizationUrl)
  }
  return started
}
