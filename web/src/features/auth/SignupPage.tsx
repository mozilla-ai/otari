import { useEffect, useState } from "react"
import { FiMail } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PublicAuthFields } from "@/features/auth/overlayPublicAuthFields"
import { useSignup } from "@/shared/api/auth"
import { ApiError, createSession } from "@/shared/api/client"
import { navigateTo } from "@/shared/helpers/appLocation"
import {
  MIN_PASSWORD_LENGTH,
  newPasswordProblem,
} from "@/shared/helpers/password"
import { emailFromRoute, inviteFromRoute } from "@/shared/helpers/routeParams"
import { useDeployment } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"
import { useAuth } from "./AuthContext"
import { AuthEmailField, AuthPasswordField } from "./AuthFields"
import { AuthHelp } from "./AuthHelp"
import {
  AuthMethodRow,
  AuthOrRule,
  AuthProviderRows,
} from "./AuthProviderButtons"
import { approvalSignUpReason, useApprovalAppName } from "./appApproval"
import {
  type OAuthProvider,
  oauthProviderLabel,
  renderableOAuthProviders,
} from "./oauthProviders"
import { leaveForOAuthProvider } from "./oauthRoundTrip"
import {
  goToPublicAuthPage,
  PublicAuthLayout,
  PublicAuthLink,
} from "./PublicAuthLayout"
import { rememberSignInAddress } from "./signInAddress"
import {
  forgetReturnTo,
  rememberReturnTo,
  returnToFromRoute,
} from "./signupReturn"
import { TermsNotice } from "./TermsNotice"

/**
 * `/signup`: register an address, or claim one an organization already invited.
 *
 * Which of the two is the deployment's own posture, published as `open_signup`
 * in the bootstrap (otari-ai#2100). Closed, the default, `POST /v1/auth/signup`
 * only ever completes an identity `organization_service` already invited and
 * creates nothing from nothing, so the copy says so:
 * a page reading as "create an account" would leave somebody who is not on the
 * roster waiting for an email that is never sent. Open, an address nobody has
 * added is registered with an organization of its own, and the same page is a
 * registration form.
 *
 * **Open, with a provider configured, the provider is the way in** and the
 * address form is folded behind "Sign up with email": full-width provider rows
 * on top, the form opening in place below them, the rows shrinking to a two-up
 * pair once it does. A closed deployment shows no provider here at all: an
 * OAuth sign-in on a closed deployment only admits an address already on the
 * roster, so offering it as a way to sign *up* would promise an account it
 * never creates. The sign-in page still offers it. With no provider configured
 * the form is simply open.
 *
 * **The response says nothing about the address**, under either posture. It is
 * enumeration-safe: unknown, already claimed, and genuinely just claimed all
 * answer the same sentence. So success navigates to `/check-email`, which is
 * written in the conditional the server's own message uses, and nothing here
 * branches on what came back.
 *
 * Where the deployment publishes terms, a notice under the ways in says that
 * signing up accepts them, and every way in sends `terms_accepted`: the
 * address form and the provider rows alike, since a provider sign-up creates
 * the account just as the form does and the gateway refuses one without the
 * acceptance (`terms_not_accepted`). It sits under the last way in on the card,
 * the button when the form is open and the email row when it is folded.
 *
 * `?email=…` prefills the address for a link that names an invited one
 * (otari#835); the accept-invitation page sets a first password itself, so
 * it no longer sends anyone here. It arrives read-only, because the invitation
 * is bound to that address and claiming a different one would answer with the
 * same enumeration-safe sentence while doing nothing at all, and it opens the
 * form, since a link naming an address is not asking to be signed up with a
 * provider. The footer offers the plain page for anyone who does need another
 * address. Not a credential and not treated as one: `POST /v1/auth/signup`
 * checks this address against the roster itself.
 */
export function SignupPage({ route }: { route: string }) {
  const signup = useSignup()
  const { recordEvent } = useTelemetry()
  const { open_signup, terms_url, oauth_providers } = useDeployment()
  const providers = open_signup ? renderableOAuthProviders(oauth_providers) : []
  // Read straight from the prop rather than held in state: `PublicAuthPage` is
  // keyed on the whole route, so a second link pasted into an open tab remounts
  // this page instead of re-rendering it with the first link's address.
  const invitedEmail = emailFromRoute(route)
  // An invitation a build mailed to `invitedEmail`: it proves the mailbox, so a
  // sign-up carrying it is verified at once and signs straight in.
  const invite = inviteFromRoute(route)
  // The page this sign-up finishes on, carried from an approval link the
  // sign-in screen was showing. Remembered for the verification link's own tab,
  // and cleared when this page names none, so an abandoned sign-up cannot steer
  // a later one.
  const returnTo = returnToFromRoute(route)
  const approvalAppName = useApprovalAppName(returnTo ?? "")
  useEffect(() => {
    rememberReturnTo(route)
  }, [route])
  const { login } = useAuth()
  const [isFormOpen, setIsFormOpen] = useState(
    () => providers.length === 0 || invitedEmail !== null,
  )
  // Whether the visitor opened the form themselves. Only then may it take
  // focus: a form that is open on arrival must not raise the soft keyboard.
  const [didOpenForm, setDidOpenForm] = useState(false)
  const [email, setEmail] = useState(() => invitedEmail ?? "")
  const [password, setPassword] = useState("")
  const [pendingProvider, setPendingProvider] = useState<string>()
  const [providerError, setProviderError] = useState<unknown>(null)

  const problem = newPasswordProblem(password, "")
  const isComplete = email.trim() !== "" && password !== ""
  const canSubmit = isComplete && problem === null
  const isBusy = signup.isPending || pendingProvider !== undefined

  // A refusal describes a call that is no longer the one being made, so typing
  // clears it. Never while one is in flight: `reset()` returns the observer to
  // idle without canceling the request, so clearing mid-call would drop the
  // `isPending` that `submit` guards on and let a keystroke start a second one.
  const clearError = () => {
    if (signup.isPending) {
      return
    }
    signup.reset()
  }

  const submit = () => {
    if (!canSubmit || isBusy) {
      return
    }
    // The attempt, recorded before the request rather than alongside its
    // outcome, so a claim that never comes back is still a step in the funnel.
    recordEvent(TELEMETRY_EVENTS.SIGNUP_STARTED, {
      authentication_method: "password",
    })
    signup.mutate(
      {
        email: email.trim(),
        password,
        // Present only where the notice was shown. Omitted rather than sent as
        // `false` on a deployment that published none, so the column records
        // an acceptance of something.
        ...(terms_url !== null ? { terms_accepted: true } : {}),
        ...(invite !== null ? { invite } : {}),
      },
      {
        onSuccess: async (response) => {
          if (response.verified) {
            recordEvent(TELEMETRY_EVENTS.SIGNUP_SUCCESS, {
              authentication_method: "password",
              requires_verification: false,
            })
            rememberSignInAddress(email.trim())
            // The account is verified either way; a sign-in that fails here
            // leaves the person on the sign-in screen with their address in it.
            const signedIn = await createSession({
              email: email.trim(),
              password,
            }).then(
              (session) => session.isOk,
              () => false,
            )
            // An approval this sign-up was finishing is the page to land on,
            // and the copy remembered for the mailed link has done its work.
            if (returnTo !== null) {
              forgetReturnTo()
            }
            navigateTo(returnTo ?? "/")
            if (signedIn) login()
            return
          }
          // Always verification-bound, and not a reading of the response: this
          // endpoint is enumeration-safe and says nothing about the address, so
          // the page navigates to check-email whatever came back.
          recordEvent(TELEMETRY_EVENTS.SIGNUP_SUCCESS, {
            authentication_method: "password",
            requires_verification: true,
          })
          rememberSignInAddress(email.trim())
          goToPublicAuthPage("/check-email?type=signup")
        },
        onError: (error) => {
          recordEvent(TELEMETRY_EVENTS.SIGNUP_FAILED, {
            authentication_method: "password",
            status: error instanceof ApiError ? error.status : undefined,
          })
        },
      },
    )
  }

  /**
   * Start an OAuth sign-up: ask the gateway for a consent URL, then leave.
   *
   * The same call the sign-in page makes, and the same callback finishes it:
   * the provider's account either resolves to an identity here or, on a
   * deployment with open signup, registers one. No success telemetry is
   * recorded here, since nothing has succeeded yet; the callback page records
   * the outcome once there is one.
   */
  const startProvider = async (provider: OAuthProvider) => {
    if (isBusy) {
      return
    }
    setProviderError(null)
    signup.reset()
    setPendingProvider(provider)
    recordEvent(TELEMETRY_EVENTS.SIGNUP_STARTED, {
      authentication_method: provider,
    })
    try {
      const started = await leaveForOAuthProvider(provider, {
        termsAccepted: terms_url !== null,
        // The callback lands here once the provider has proved the address, so
        // a sign-up that finishes on an approval does not need the person to
        // find the terminal again.
        returnRoute: returnTo ?? "/",
      })
      if (started.isOk) {
        // Leaving for the provider is this flow's own hand-off to the page:
        // the callback navigates from what it was handed, not from storage.
        forgetReturnTo()
        return
      }
      recordEvent(TELEMETRY_EVENTS.SIGNUP_FAILED, {
        authentication_method: provider,
        status: started.status,
      })
      setProviderError(
        new Error(
          started.message ??
            `${oauthProviderLabel(provider)} sign-up is not available on this gateway.`,
        ),
      )
      setPendingProvider(undefined)
    } catch (caught) {
      recordEvent(TELEMETRY_EVENTS.SIGNUP_FAILED, {
        authentication_method: provider,
        status: caught instanceof ApiError ? caught.status : undefined,
      })
      setProviderError(caught)
      setPendingProvider(undefined)
    }
  }

  const terms =
    terms_url === null ? null : (
      <TermsNotice
        termsUrl={terms_url}
        action={open_signup ? "signing up" : "claiming your account"}
      />
    )

  return (
    <PublicAuthLayout
      isBusy={isBusy}
      title={open_signup ? "Create your account" : "Claim your account"}
      description={
        open_signup
          ? returnTo
            ? approvalSignUpReason(approvalAppName)
            : "One account for every model."
          : "Set a password for the address your organization invited. You will confirm the address by email before your first sign-in."
      }
      footer={
        <div className="otari-auth-actions flex flex-wrap items-center justify-between gap-x-4">
          <PublicAuthLink to={returnTo ?? "/"}>Sign in instead</PublicAuthLink>
          <AuthHelp offersRecovery />
        </div>
      }
    >
      <div className="flex flex-col">
        {/* Whatever an edition puts above the address (the data region). Its
            own wrapper so the gap below it exists only when it rendered. */}
        <div className="pb-3 empty:hidden">
          <PublicAuthFields page="signup" isBusy={isBusy} />
        </div>

        {providers.length > 0 ? (
          <>
            <AuthProviderRows
              providers={providers}
              layout={isFormOpen ? "two-up" : "stacked"}
              verb="Sign up"
              pendingProvider={pendingProvider}
              isDisabled={signup.isPending}
              onSelect={(provider) => void startProvider(provider)}
            />
            {providerError ? (
              <div className="pt-3">
                <ErrorBanner error={providerError} />
              </div>
            ) : null}
            <AuthOrRule />
          </>
        ) : null}

        {isFormOpen ? (
          <form
            className="flex flex-col gap-3"
            aria-busy={signup.isPending}
            onSubmit={(event) => {
              event.preventDefault()
              submit()
            }}
          >
            <AuthEmailField
              value={email}
              onChange={(next) => {
                setEmail(next)
                clearError()
              }}
              isReadOnly={invitedEmail !== null}
              autoFocus={didOpenForm}
              description={
                invitedEmail
                  ? "The address your invitation was sent to, which is the one it can claim."
                  : open_signup
                    ? undefined
                    : "The address your organization invited. Another address has nothing to claim."
              }
            />
            {/* Directly under the field rather than in the footer: this is the
                way out of a prefill that is wrong for whoever is reading, and
                someone who has just tried to type over a read-only field is
                looking here, not three rows below the submit button. */}
            {invitedEmail ? (
              <PublicAuthLink to="/signup">
                Claim a different address instead
              </PublicAuthLink>
            ) : null}
            <AuthPasswordField
              label="Password"
              value={password}
              onChange={(next) => {
                setPassword(next)
                clearError()
              }}
              autoComplete="new-password"
              canReveal
              description={`At least ${MIN_PASSWORD_LENGTH} characters.`}
              errorMessage={problem ?? undefined}
            />

            <ErrorBanner error={signup.error} />

            {/* Not `isPending`, and not `isDisabled`: both land on the product's
                one disabled treatment, which reads as refused. A submit in
                flight is working, so the fill stays, the press is blocked by
                hand (`pointer-events`, plus the guard in `submit` for the
                keyboard) and the form's `aria-busy` says what is happening,
                the way `FormDialog` does it. */}
            <Button
              type="submit"
              variant="primary"
              fullWidth
              isDisabled={!canSubmit || pendingProvider !== undefined}
              className={`h-11 ${signup.isPending ? "pointer-events-none" : ""}`}
            >
              {signup.isPending
                ? open_signup
                  ? "Creating account…"
                  : "Claiming account…"
                : open_signup
                  ? "Create account"
                  : "Claim account"}
            </Button>
            {terms}
          </form>
        ) : (
          <AuthMethodRow
            icon={FiMail}
            isDisabled={isBusy}
            onPress={() => {
              setDidOpenForm(true)
              setIsFormOpen(true)
            }}
          >
            Sign up with email
          </AuthMethodRow>
        )}
        {isFormOpen || terms === null ? null : (
          <div className="pt-4">{terms}</div>
        )}
      </div>
    </PublicAuthLayout>
  )
}
