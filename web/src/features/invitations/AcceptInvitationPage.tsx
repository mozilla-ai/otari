/**
 * The page an accept link lands on: `/accept-invitation#token=...`.
 *
 * Deliberately not one of `src/routes/`'s files. Every route there lives
 * behind `App.tsx`'s auth gate (`DeploymentRoot` renders `<Login/>` instead
 * of the router when a session is required and absent), and reading an
 * invitation needs neither a session nor the master key. `App.tsx` renders
 * this component directly, ahead of that gate.
 *
 * Reading the link and declining it are public. Accepting is not: a token says
 * which invitation is being answered and cannot say who is joining, so the
 * invitation admits the signed-in account, and only where that account holds
 * the invited address. A visitor with no session is therefore shown what the
 * invitation offers and then sent to get one, by the sign-in screen rendered
 * at this same URL, so the link is still in the address bar when they return.
 */

import { Button } from "@heroui/react"
import { useState } from "react"
import type { CallerIdentity } from "@/client"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { useAuth } from "@/features/auth/AuthContext"
import { Login } from "@/features/auth/Login"
import { LoginPageShell } from "@/features/auth/LoginPageShell"
import {
  goToPublicAuthPage,
  PublicAuthLink,
} from "@/features/auth/PublicAuthLayout"
import { rememberSignInAddress } from "@/features/auth/signInAddress"
import { rememberSignInReason } from "@/features/auth/signInReason"
import { useProfile } from "@/shared/api/auth"
import { ApiError } from "@/shared/api/client"
import {
  useAcceptInvitation,
  useDeclineInvitation,
  useValidateInvitation,
} from "@/shared/api/organizations"
import { currentRoute } from "@/shared/helpers/appLocation"
import { tokenFromRoute } from "@/shared/helpers/routeParams"
import {
  forgetInvitationToken,
  readInvitationToken,
  rememberInvitationToken,
} from "./invitationHandoff"

/**
 * Whose session this browser holds, against the invited address.
 *
 * `"invited"` only when the session's address is known and is the invited one.
 * An address that cannot be known (an account with none, or a gateway older
 * than the profile read, which 404s) counts as someone else's, since the server
 * would refuse the accept for it too. Any other failed read is `"unreadable"`:
 * neither answer can be claimed, so the page holds its actions.
 */
type SessionStanding =
  | "signed-out"
  | "checking"
  | "unreadable"
  | "invited"
  | "someone-else"

function sessionStanding(
  isAuthenticated: boolean,
  profile: { data?: CallerIdentity; error: unknown; isPending: boolean },
  invitedEmail: string | undefined,
): SessionStanding {
  if (!isAuthenticated) {
    return "signed-out"
  }
  if (profile.isPending) {
    return "checking"
  }
  if (
    profile.error &&
    !(profile.error instanceof ApiError && profile.error.status === 404)
  ) {
    return "unreadable"
  }
  const sessionEmail = profile.data?.email
  return sessionEmail &&
    invitedEmail &&
    sessionEmail.toLowerCase() === invitedEmail.toLowerCase()
    ? "invited"
    : "someone-else"
}

/** The English list a sentence wants: "a", "a and b", "a, b and c". */
function listed(names: readonly string[]): string {
  if (names.length < 3) {
    return names.join(" and ")
  }
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`
}

export function AcceptInvitationPage() {
  // Read once, safely: App.tsx renders this keyed on the route
  // (`<AcceptInvitationPage key={route} />`), so a *different* invitation link
  // opened in the same tab remounts a fresh instance of this component rather
  // than re-rendering this one with a stale token frozen in its initial state.
  //
  // The kept token is the fallback: a return from sign-up reaches this path
  // without the fragment.
  const [token] = useState(
    () => tokenFromRoute(currentRoute()) ?? readInvitationToken(),
  )
  const preview = useValidateInvitation(token)
  const accept = useAcceptInvitation()
  const decline = useDeclineInvitation()
  const { isAuthenticated, logout } = useAuth()
  // The profile rather than the organization context, which 404s for a caller
  // with no organization and so cannot say whose session this is.
  const profile = useProfile(isAuthenticated)
  const sessionEmail = profile.data?.email ?? ""
  const invitedEmail = preview.data?.invited_email
  const standing = sessionStanding(isAuthenticated, profile, invitedEmail)
  // Set by this browser, not the server. The sign-in screen renders at this same
  // URL, so signing in re-renders this page with the link still in the address bar.
  const [isSigningIn, setIsSigningIn] = useState(false)

  if (isSigningIn && standing === "signed-out") {
    return <Login />
  }

  const answered = accept.isSuccess || decline.isSuccess

  return (
    <LoginPageShell>
      <h1 className="text-display">Organization invitation</h1>

      {token === "" ? (
        <>
          <ErrorBanner
            error={
              new Error(
                "This link is missing its invitation token, so there is nothing to answer.",
              )
            }
          />
          {/* A refusal still owes a door. */}
          <PublicAuthLink to="/">Back to sign in</PublicAuthLink>
        </>
      ) : accept.isSuccess ? (
        // Ahead of the preview's own branches, because the preview refuses a
        // token that has been spent: a refetch after this accept (a reconnect
        // is enough) would otherwise replace what happened with "already used".
        <>
          {/* No article before the role: two of the three ("a owner", "a
              admin") read wrong, and the roles are the server's words. */}
          <p className="text-sm text-foreground">
            You are now a member of{" "}
            <strong>{accept.data.organization_name}</strong>, with the{" "}
            <strong>{accept.data.role}</strong> role.
          </p>
          <Button
            variant="primary"
            fullWidth
            onPress={() => {
              forgetInvitationToken()
              goToPublicAuthPage("/")
            }}
          >
            Go to the dashboard
          </Button>
        </>
      ) : decline.isSuccess ? (
        <>
          <p className="text-sm text-foreground">
            This invitation has been declined, and its link no longer works.
          </p>
          <PublicAuthLink to="/">Back to sign in</PublicAuthLink>
        </>
      ) : preview.isLoading || standing === "checking" ? (
        <p className="text-sm text-muted">Checking your invitation…</p>
      ) : preview.error ? (
        <>
          <ErrorBanner error={preview.error} />
          <PublicAuthLink to="/">Back to sign in</PublicAuthLink>
        </>
      ) : preview.data ? (
        <>
          <p className="text-sm text-foreground">
            <strong>{preview.data.organization_name}</strong> has invited{" "}
            <strong>{preview.data.invited_email}</strong> to join with the{" "}
            <strong>{preview.data.role}</strong> role.
          </p>
          {preview.data.inviter_name || preview.data.inviter_email ? (
            <p className="text-xs text-muted">
              Invited by{" "}
              {preview.data.inviter_name ?? preview.data.inviter_email}.
            </p>
          ) : null}
          {preview.data.workspace_names.length > 0 ? (
            <p className="text-xs text-muted">
              Joining {listed(preview.data.workspace_names)}.
            </p>
          ) : null}
          {preview.data.proven_domains.length > 0 ? (
            <p className="text-xs text-muted">
              This organization has proven {listed(preview.data.proven_domains)}
              .
            </p>
          ) : null}

          {standing === "unreadable" ? (
            // Either action would be a guess about whose session this is.
            <ErrorBanner error={profile.error} />
          ) : standing === "someone-else" ? (
            <>
              <InfoBanner tone="warning">
                This invitation is for {preview.data.invited_email}, and you're
                signed in as {sessionEmail || "someone else"}. Sign out to
                accept it as {preview.data.invited_email}.
              </InfoBanner>
              <Button variant="primary" fullWidth onPress={() => void logout()}>
                Sign out and continue
              </Button>
            </>
          ) : standing === "invited" ? (
            <>
              <ErrorBanner error={accept.error} />
              <Button
                variant="primary"
                fullWidth
                isPending={accept.isPending}
                onPress={() =>
                  accept.mutate({ token }, { onSuccess: forgetInvitationToken })
                }
              >
                Accept invitation
              </Button>
            </>
          ) : (
            <>
              <InfoBanner>
                Joining takes an account holding {preview.data.invited_email},
                so sign in or create one to accept.
              </InfoBanner>
              <Button
                variant="primary"
                fullWidth
                onPress={() => {
                  // A provider round trip returns here without the fragment the
                  // token rides in, so it is kept before the visitor leaves.
                  rememberInvitationToken(token)
                  rememberSignInAddress(preview.data.invited_email)
                  rememberSignInReason(
                    `Sign in to join ${preview.data.organization_name}.`,
                  )
                  setIsSigningIn(true)
                }}
              >
                Sign in to accept
              </Button>
              {/* The token travels in this browser rather than in the link, so
                  the sign-up page can prove the address with it and come back
                  here without it ever reaching a server. */}
              <PublicAuthLink
                to={`/signup?email=${encodeURIComponent(preview.data.invited_email)}&returnTo=${encodeURIComponent("/accept-invitation")}`}
                onPress={() => rememberInvitationToken(token)}
              >
                Create an account instead
              </PublicAuthLink>
            </>
          )}

          {answered ? null : (
            <>
              <ErrorBanner error={decline.error} />
              <Button
                variant="ghost"
                fullWidth
                isPending={decline.isPending}
                onPress={() =>
                  decline.mutate(
                    { token },
                    { onSuccess: forgetInvitationToken },
                  )
                }
              >
                Decline invitation
              </Button>
            </>
          )}
        </>
      ) : null}
    </LoginPageShell>
  )
}
