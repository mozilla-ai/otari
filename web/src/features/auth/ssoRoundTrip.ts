import { type SsoStartResult, startSsoSignIn } from "@/shared/api/client"
import { routeWithoutFragment } from "@/shared/helpers/appLocation"

import { goToPublicAuthPage } from "./PublicAuthLayout"
import { resolveSignInReturnRoute } from "./publicAuthPaths"

/**
 * Where the CSRF `state`, the organization's slug and the terms acceptance
 * wait while the browser is away at the organization's own identity provider.
 *
 * `sessionStorage`, scoped to the tab that started the sign-in and gone once
 * it is read. The slug names the organization's connection to continue with
 * or, on a refusal that asks for the terms, to retry.
 */
const STATE_KEY = "otari.sso.state"
const SLUG_KEY = "otari.sso.slug"
const NAME_KEY = "otari.sso.name"
const TERMS_KEY = "otari.sso.terms-accepted"
/** Set when the person checked the IP consent box before leaving. */
const IP_CONSENT_KEY = "otari.sso.ip-consent"
const RETURN_KEY = "otari.sso.return-route"

interface RoundTripOptions {
  termsAccepted?: boolean
  ipConsent?: boolean
  /** The organization's own name, to show on returning rather than its slug. */
  organizationName?: string
  /** Home unless the page starting the round trip stands in for another. */
  returnRoute?: string
}

/** Remember the slug, the state, the terms acceptance and the page to return to, for the round trip about to start. */
export function rememberSsoState(
  slug: string,
  state: string,
  {
    termsAccepted = false,
    ipConsent = false,
    returnRoute = "/",
    organizationName,
  }: RoundTripOptions = {},
): void {
  window.sessionStorage.setItem(STATE_KEY, state)
  window.sessionStorage.setItem(SLUG_KEY, slug)
  if (organizationName === undefined) {
    window.sessionStorage.removeItem(NAME_KEY)
  } else {
    window.sessionStorage.setItem(NAME_KEY, organizationName)
  }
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
export function takeSsoState(): {
  organizationName: string | null
  slug: string
  state: string
  termsAccepted: boolean
  ipConsent: boolean
} {
  const slug = window.sessionStorage.getItem(SLUG_KEY) ?? ""
  const organizationName = window.sessionStorage.getItem(NAME_KEY)
  const state = window.sessionStorage.getItem(STATE_KEY) ?? ""
  const termsAccepted = window.sessionStorage.getItem(TERMS_KEY) === "true"
  const ipConsent = window.sessionStorage.getItem(IP_CONSENT_KEY) === "true"
  window.sessionStorage.removeItem(SLUG_KEY)
  window.sessionStorage.removeItem(NAME_KEY)
  window.sessionStorage.removeItem(STATE_KEY)
  window.sessionStorage.removeItem(TERMS_KEY)
  window.sessionStorage.removeItem(IP_CONSENT_KEY)
  return { organizationName, slug, state, termsAccepted, ipConsent }
}

/**
 * Take the page to return to, cleared with the state whatever the outcome, and
 * checked on the way out: storage is not a source to navigate on unchecked.
 */
export function takeSsoReturnRoute(): string {
  const stored = window.sessionStorage.getItem(RETURN_KEY) ?? ""
  window.sessionStorage.removeItem(RETURN_KEY)
  return resolveSignInReturnRoute(stored)
}

/**
 * Send the browser to one organization's own identity provider, with whatever
 * finishing the sign-in will need already held.
 *
 * Returns a refusal where one will not start; otherwise the tab is already
 * navigating to that provider.
 */
export async function leaveForSsoConnection(
  slug: string,
  options: RoundTripOptions = {},
): Promise<SsoStartResult> {
  const started = await startSsoSignIn(slug)
  if (started.isOk) {
    rememberSsoState(slug, started.state, options)
    goToPublicAuthPage(`/sso/${encodeURIComponent(slug)}`)
    window.location.assign(started.authorizationUrl)
  }
  return started
}
