import { Button } from "@heroui/react"
import { useState } from "react"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { useMailedLinkStatus, useResetPassword } from "@/shared/api/auth"
import {
  MIN_PASSWORD_LENGTH,
  newPasswordProblem,
} from "@/shared/helpers/password"
import { tokenFromRoute } from "@/shared/helpers/routeParams"
import { useDeployment } from "@/shared/hooks/useDeployment"

import { AuthPasswordField } from "./AuthFields"
import { IpConsentCheckbox } from "./IpConsentCheckbox"
import { PublicAuthLayout, PublicAuthLink } from "./PublicAuthLayout"
import { TermsNotice } from "./TermsNotice"
import { CheckingLinkPanel, UnusableLinkPanel } from "./UnusableLinkPanel"

/**
 * `/reset-password#token=…`: the page the mailed reset link lands on.
 *
 * Arrival only asks whether the link can still be used, which does not use it,
 * so a spent or expired link says so before a password is typed. The new
 * password is what completes the reset. No current password is asked for,
 * which is the entire point of a reset; the token in the link is the proof.
 *
 * No session is minted on success, and the sign-in screen is where the caller
 * goes next. The gateway revokes every other session this identity holds as
 * part of the reset, so a session opened before the account was recovered does
 * not outlive it.
 *
 * The same link sets a first password for an account somebody added or
 * invited, so where the deployment publishes terms the page carries the
 * notice and sends the acceptance, as on signup. The gateway records it only
 * for an account that has accepted none.
 */
export function ResetPasswordPage({ route }: { route: string }) {
  const token = tokenFromRoute(route)
  const reset = useResetPassword()
  const linkStatus = useMailedLinkStatus("reset", token ?? "")
  const { terms_url } = useDeployment()
  const [password, setPassword] = useState("")
  const [confirmPassword, setConfirmPassword] = useState("")
  const [ipConsent, setIpConsent] = useState(false)

  const problem = newPasswordProblem(password, confirmPassword)
  const isComplete = password !== "" && confirmPassword !== ""
  const canSubmit = token !== null && isComplete && problem === null

  // A refusal describes a call that is no longer the one being made, so typing
  // clears it. Never while one is in flight: `reset()` returns the observer to
  // idle without canceling the request, so clearing mid-call would drop the
  // `isPending` that `submit` guards on and let a keystroke start a second one.
  const clearError = () => {
    if (reset.isPending) {
      return
    }
    reset.reset()
  }

  const submit = () => {
    if (!canSubmit || reset.isPending) {
      return
    }
    reset.mutate({
      token,
      new_password: password,
      ...(terms_url !== null ? { terms_accepted: true } : {}),
      ...(ipConsent ? { ip_consent: true } : {}),
    })
  }

  if (token === null) {
    return (
      <PublicAuthLayout
        title="Reset your password"
        footer={
          <>
            <PublicAuthLink to="/recover-password">
              Request a new reset link
            </PublicAuthLink>
            <PublicAuthLink to="/">Back to sign in</PublicAuthLink>
          </>
        }
      >
        <ErrorBanner
          error={
            new Error(
              "This link is missing its reset token, so there is no password to set.",
            )
          }
        />
      </PublicAuthLayout>
    )
  }

  if (reset.isSuccess) {
    return (
      <PublicAuthLayout
        title="Password updated"
        description="Sign in with your new password. Any other session this account held has ended."
        footer={<PublicAuthLink to="/">Go to sign in</PublicAuthLink>}
      >
        <p role="status" className="text-center text-sm text-success">
          Your password has been reset.
        </p>
      </PublicAuthLayout>
    )
  }

  if (linkStatus.isLoading) {
    return <CheckingLinkPanel title="Set a new password" />
  }

  // A check that failed leaves the form up: submitting still gets the
  // gateway's own answer.
  if (linkStatus.data === "expired" || linkStatus.data === "invalid") {
    return (
      <UnusableLinkPanel
        status={linkStatus.data}
        renew={{ to: "/recover-password", label: "Request a new reset link" }}
      />
    )
  }

  return (
    <PublicAuthLayout
      title="Set a new password"
      description="Choose the password you will sign in with from now on."
      footer={
        <>
          <PublicAuthLink to="/recover-password">
            Request a new reset link
          </PublicAuthLink>
          <PublicAuthLink to="/">Back to sign in</PublicAuthLink>
        </>
      }
    >
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault()
          submit()
        }}
      >
        <AuthPasswordField
          label="New password"
          value={password}
          onChange={(next) => {
            setPassword(next)
            clearError()
          }}
          autoComplete="new-password"
          description={`At least ${MIN_PASSWORD_LENGTH} characters.`}
          errorMessage={problem ?? undefined}
        />
        <AuthPasswordField
          label="Confirm new password"
          value={confirmPassword}
          onChange={(next) => {
            setConfirmPassword(next)
            clearError()
          }}
          autoComplete="new-password"
        />
        <IpConsentCheckbox
          isSelected={ipConsent}
          onChange={setIpConsent}
          isDisabled={reset.isPending}
        />
        <ErrorBanner error={reset.error} />
        <Button
          type="submit"
          variant="primary"
          fullWidth
          isPending={reset.isPending}
          isDisabled={!canSubmit}
        >
          Set password
        </Button>
        {terms_url !== null ? (
          <TermsNotice termsUrl={terms_url} action="setting a password" />
        ) : null}
      </form>
    </PublicAuthLayout>
  )
}
