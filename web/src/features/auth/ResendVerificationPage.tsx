import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PublicAuthFields } from "@/features/auth/overlayPublicAuthFields"
import { useResendVerification } from "@/shared/api/auth"
import { useDeployment } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"

import { AuthEmailField } from "./AuthFields"
import {
  goToPublicAuthPage,
  PublicAuthLayout,
  PublicAuthLink,
} from "./PublicAuthLayout"
import { readSignInAddress, rememberSignInAddress } from "./signInAddress"
import { TurnstileWidget } from "./TurnstileWidget"

/**
 * `#/resend-verification`: mail a fresh verification link.
 *
 * Reached from the check-email page, from a verification link that had already
 * expired, and from the sign-in screen, because the gateway's own refusal for
 * an unverified identity tells the caller to request a new one and would
 * otherwise be a dead end.
 *
 * Enumeration-safe like signup, so success goes to `#/check-email?type=resend`
 * without reading the response: the server sends the same sentence whether the
 * address is unknown, already verified, or genuinely just re-sent. The address
 * typed on the page before is filled in, and goes on to the check-email page.
 *
 * Where the bootstrap publishes a `turnstile_site_key`, a Turnstile widget sits
 * above the button, which stays disabled until it hands over a token; a refused
 * send remounts it for a fresh one, since the gateway spends a token either way.
 */
export function ResendVerificationPage() {
  const resend = useResendVerification()
  const { recordEvent } = useTelemetry()
  const { turnstile_site_key } = useDeployment()
  const [email, setEmail] = useState(readSignInAddress)
  const [captchaToken, setCaptchaToken] = useState("")
  // Bumped after a refused send, which remounts the widget for a new token.
  const [captchaAttempt, setCaptchaAttempt] = useState(0)
  const hasCaptcha = turnstile_site_key === null || captchaToken !== ""

  // A refusal describes a call that is no longer the one being made, so typing
  // clears it. Never while one is in flight: `reset()` returns the observer to
  // idle without canceling the request, so clearing mid-call would drop the
  // `isPending` that `submit` guards on and let a keystroke start a second one.
  const clearError = () => {
    if (resend.isPending) {
      return
    }
    resend.reset()
  }

  const submit = () => {
    if (email.trim() === "" || !hasCaptcha || resend.isPending) {
      return
    }
    const body = {
      email: email.trim(),
      ...(turnstile_site_key !== null ? { captcha_token: captchaToken } : {}),
    }
    resend.mutate(body, {
      onSuccess: () => {
        // On the send rather than on the click, so a request the gateway
        // refused is not counted as a link somebody was sent. Enumeration-safe
        // like signup, so there is nothing in the response to read.
        recordEvent(TELEMETRY_EVENTS.RESEND_VERIFICATION_CLICKED)
        rememberSignInAddress(email.trim())
        goToPublicAuthPage("#/check-email?type=resend")
      },
      onError: () => {
        if (turnstile_site_key !== null) {
          setCaptchaToken("")
          setCaptchaAttempt((attempt) => attempt + 1)
        }
      },
    })
  }

  return (
    <PublicAuthLayout
      isBusy={resend.isPending}
      title="Send a new verification link"
      description="Enter the address you signed up with and we will mail a fresh link."
      footer={<PublicAuthLink to="#/">Back to sign in</PublicAuthLink>}
    >
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault()
          submit()
        }}
      >
        <PublicAuthFields
          page="resend-verification"
          isBusy={resend.isPending}
        />
        <AuthEmailField
          value={email}
          onChange={(next) => {
            setEmail(next)
            clearError()
          }}
        />
        {turnstile_site_key !== null ? (
          <TurnstileWidget
            key={captchaAttempt}
            siteKey={turnstile_site_key}
            action="resend_verification"
            onToken={setCaptchaToken}
          />
        ) : null}
        <ErrorBanner error={resend.error} />
        <Button
          type="submit"
          variant="primary"
          fullWidth
          isPending={resend.isPending}
          isDisabled={email.trim() === "" || !hasCaptcha}
        >
          Send link
        </Button>
      </form>
    </PublicAuthLayout>
  )
}
