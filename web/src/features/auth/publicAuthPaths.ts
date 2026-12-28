import { routePath } from "@/shared/helpers/appLocation"
import type { OAuthProvider } from "./oauthProviders"

// Paths that render in front of a session, and what each one needs from the
// deployment before it can work.
//
// Deliberately outside `src/routes/` because `DeploymentRoot` renders them
// ahead of the session gate. Paths such as `/verify-email`, `/reset-password`,
// and `/sign-in/<provider>/callback` are shared contracts with links and
// redirects emitted by the gateway.

/**
 * Whether a page's flow can work at all on this deployment.
 *
 * `mail` means the flow starts by sending a message: `POST /v1/auth/signup`,
 * `/resend-verification` and `/password/reset` each call `require_can_deliver()`
 * and refuse with a 503 unless a link reaches a mailbox, which needs a transport
 * and a public URL of this gateway's own to put in the link. The bootstrap's
 * `mail` publishes the same fact, so the affordance is hidden rather than offered
 * and then refused, as the invitation form already is.
 *
 * `oauth` means the flow needs the page's own provider configured on this
 * deployment: the bootstrap's `oauth_providers` lists one entry per provider
 * with a client ID, a secret, and a public base URL to build a redirect URI
 * from, and a provider missing from it can neither issue an authorization URL
 * nor spend a code. The sign-in screen drops the button, and the callback URL a
 * provider or a bookmark still reaches answers with a panel saying so.
 *
 * `none` is a page reached only after something else already proved itself: a
 * mailed link's token, an authorization code an identity provider's own
 * redirect carries, or the first-run setup key the gateway prints in its own
 * log (`/setup#key=…`, `services/master_key_service.py`). Nothing here sends
 * anything, so refusing it on today's configuration would strand a proof that
 * still works.
 */
type PublicAuthRequirement = "mail" | "oauth" | "none"

/**
 * The callback path every OAuth provider this dashboard renders must have.
 *
 * Derived from the `OAuthProvider` union rather than written out, so the table
 * below cannot fall behind `oauthProviders.ts`. Forgetting an entry used to be
 * silent and expensive: the sign-in screen renders the button, the gateway
 * redirects to `/sign-in/<provider>/callback`, `publicAuthPath` answers `null`,
 * `DeploymentRoot` falls through to the auth gate, and the person lands back on
 * the sign-in screen with their authorization code silently unspent and nothing
 * anywhere saying why.
 *
 * The gateway guards its own half of the same pair at import
 * (`assert set(_PROVIDERS) == set(OAUTH_PROVIDERS)` in `services/oauth_service.py`),
 * and the nav registry guards its capability pair the same way. This is that
 * check, moved from a test into the type: adding a provider without its callback
 * path is a compile error rather than a runtime dead end.
 */
type OAuthCallbackPath = `/sign-in/${OAuthProvider}/callback`

export const PUBLIC_AUTH_PAGES = {
  "/signup": "mail",
  "/check-email": "mail",
  "/resend-verification": "mail",
  "/recover-password": "mail",
  "/verify-email": "none",
  "/reset-password": "none",
  "/setup": "none",
  // Spelled out per provider rather than matched with a parameter, so this
  // table stays the single closed list of what renders in front of a session
  // and `publicAuthPath` keeps answering on an exact lookup. The `satisfies`
  // below is what keeps that spelling-out honest.
  "/sign-in/google/callback": "oauth",
  "/sign-in/github/callback": "oauth",
  // Fixed for every organization's own connection alike, never per-provider:
  // the deployment publishes no list to gate this on, the way `oauth_providers`
  // gates the pair above, so it is always open.
  "/sign-in/sso/callback": "none",
} as const satisfies Record<string, PublicAuthRequirement> &
  Record<OAuthCallbackPath, "oauth">

export type PublicAuthPath = keyof typeof PUBLIC_AUTH_PAGES

/**
 * Which public auth page a route names, or null when it names none of them.
 *
 * Matched on the path alone, so a query string or fragment (`#token=…`,
 * `?type=…`) does not have to be parsed here and cannot make a known path
 * unrecognizable.
 */
export function publicAuthPath(route: string): PublicAuthPath | null {
  const path = routePath(route)
  // `Object.hasOwn`, not `in`: `in` walks the prototype chain, so `/toString`
  // would be answered as a page this table does not hold and the exhaustive
  // switch that renders one would fall off the end into a blank screen.
  return Object.hasOwn(PUBLIC_AUTH_PAGES, path)
    ? (path as PublicAuthPath)
    : null
}

/**
 * Whether `App.tsx`'s `DeploymentRoot` renders this path itself, ahead of the
 * router: the accept-invitation page and every public auth page.
 */
export function rendersAheadOfRouter(pathname: string): boolean {
  return (
    isAcceptInvitationPath(pathname) ||
    isSsoAuthorizePath(pathname) ||
    publicAuthPath(pathname) !== null
  )
}

/**
 * Where a sign-in begun on `route` lands once it succeeds: that page when it is
 * one to come back to, else the home page.
 *
 * Only a root-relative path is accepted, and the caller hands it to
 * `navigateTo`, which puts it under this build's base, so the result cannot
 * leave this document; `//` and `/\` are refused too, since either reads as
 * another origin to anything that later treats the path as a URL.
 */
export function resolveSignInReturnRoute(route: string): string {
  return /^\/(?![/\\])/.test(route) && isWorthReturningTo(route) ? route : "/"
}

/**
 * Whether a sign-in begun on this page should come back to it.
 *
 * A page rendered ahead of the router has nothing left to do for a session, so
 * returning to one would land on a spent token or a finished callback. The
 * accept-invitation page is the exception, and the only one: its token is spent
 * by accepting, which needs the session, so signing in leaves the link working
 * and the visitor still owes it an answer.
 */
function isWorthReturningTo(route: string): boolean {
  return isAcceptInvitationPath(route) || !rendersAheadOfRouter(route)
}

/**
 * Whether a route names the accept-invitation page, matched on the path alone
 * as `publicAuthPath` matches, so its `#token=…` is ignored.
 */
export function isAcceptInvitationPath(route: string): boolean {
  return routePath(route) === "/accept-invitation"
}

/**
 * The organization slug a route names for a sign-in through its own
 * connection, or null for any other path. Matched on the path alone, so a
 * query string does not hide it.
 */
export function ssoAuthorizeSlug(route: string): string | null {
  const path = routePath(route)
  const match = /^\/sso\/([^/]+)$/.exec(path)
  if (!match) {
    return null
  }
  try {
    return decodeURIComponent(match[1])
  } catch {
    return null
  }
}

/**
 * Whether a route names a sign-in through one organization's own connection:
 * a direct link naming its slug, or that same shape set while a sign-in
 * started elsewhere is already under way.
 */
export function isSsoAuthorizePath(route: string): boolean {
  return ssoAuthorizeSlug(route) !== null
}

/** Which provider an OAuth callback path finishes, or null for any other page. */
export function oauthCallbackProvider(path: PublicAuthPath): string | null {
  const match = /^\/sign-in\/([^/]+)\/callback$/.exec(path)
  return match?.[1] ?? null
}

/** What the deployment offers, as the availability check below reads it. */
export interface PublicAuthDeployment {
  mailDelivers: boolean
  /** The bootstrap's `oauth_providers`, verbatim. */
  oauthProviders: readonly string[]
}

/** Whether a page's flow can run at all on a deployment in this state. */
export function isPublicAuthPageAvailable(
  path: PublicAuthPath,
  deployment: PublicAuthDeployment,
): boolean {
  switch (PUBLIC_AUTH_PAGES[path]) {
    case "none":
      return true
    case "mail":
      return deployment.mailDelivers
    case "oauth": {
      const provider = oauthCallbackProvider(path)
      return provider !== null && deployment.oauthProviders.includes(provider)
    }
  }
}
