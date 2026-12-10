/**
 * The app approval a route asks a visitor to sign in for, and how the pages in
 * front of a session name it.
 *
 * `otari setup` sends a person to `/oauth/authorize?client_id=…&redirect_uri=…`,
 * and `App.tsx`'s `DeploymentRoot` answers that route with the sign-in screen
 * until a session exists. Saying which app is asking is what turns that screen
 * from an unexplained login into the step the person came for.
 *
 * The name comes from the same public endpoint the consent screen asks
 * (`GET /oauth/apps/clients`), which needs no session, so the card and the page
 * behind it cannot disagree about who is asking.
 */

import { useOAuthApp } from "@/shared/api/oauthApps"
import { routePath, routeSearchParams } from "@/shared/helpers/appLocation"

/** The app an `/oauth/authorize` route asks to approve. */
export interface AppApprovalRequest {
  clientId: string
  redirectUri: string
}

/**
 * The app approval a route names, or null for any other route.
 *
 * Matched on the path alone, like `publicAuthPath`, so the query string is the
 * approval's own parameters and nothing else. Both are required: they are what
 * the endpoint resolving the app reads, and an approval missing one is not a
 * consent screen that could complete.
 */
export function approvalInRoute(route: string): AppApprovalRequest | null {
  if (routePath(route) !== "/oauth/authorize") {
    return null
  }
  const params = routeSearchParams(route)
  const clientId = params.get("client_id") ?? ""
  const redirectUri = params.get("redirect_uri") ?? ""
  return clientId !== "" && redirectUri !== ""
    ? { clientId, redirectUri }
    : null
}

/**
 * The sign-in card's description for an approval, naming the app once it is
 * known. "this app" is the fallback for the moment before the gateway answers
 * and for a gateway that does not know the client at all.
 */
export function approvalSignInReason(appName: string | null): string {
  return `Sign in to approve ${appName ?? "this app"}.`
}

/** The sign-up card's description for the same approval. */
export function approvalSignUpReason(appName: string | null): string {
  return `Create an account to approve ${appName ?? "this app"}.`
}

/**
 * The name of the app a route asks to approve, or null for any other route and
 * until the gateway answers.
 *
 * The same query `AppAuthorizationPage` makes, under the same key, so a
 * session that reaches the consent screen after signing in reads the name the
 * card already fetched. Asked only on an approval route: every other page in
 * front of a session would pay a request for an answer it never shows.
 *
 * A refusal (a gateway that registers no apps answers 404) leaves the caller's
 * fallback wording in place rather than an error. The approval itself reports
 * what is wrong once there is a session, which is the page that can act on it.
 */
export function useApprovalAppName(route: string): string | null {
  const approval = approvalInRoute(route)
  const app = useOAuthApp(
    approval?.clientId ?? "",
    approval?.redirectUri ?? "",
    { enabled: approval !== null },
  )
  return app.data?.name ?? null
}
