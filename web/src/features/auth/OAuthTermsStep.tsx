import { useState } from "react"

import { IpConsentCheckbox } from "./IpConsentCheckbox"
import { OAuthContinueRows } from "./OAuthContinueRows"
import { isOAuthProvider, oauthProviderLabel } from "./oauthProviders"
import { PublicAuthLayout, PublicAuthLink } from "./PublicAuthLayout"
import { TermsNotice } from "./TermsNotice"

/**
 * What the callback page shows when the gateway refused a sign-in that would
 * set up the person's account here because the published terms were not
 * accepted (`terms_not_accepted`).
 *
 * Reached from a provider button that asks for no terms, the sign-in screen's
 * above all: signing in there creates an account on an open deployment, and is
 * the first way in for somebody an organization added. The refusal kept
 * nothing, so accepting the terms here and going back to the provider is a
 * complete second attempt rather than a resumption.
 */
export function OAuthTermsStep({
  provider,
  termsUrl,
  returnRoute,
}: {
  provider: string
  termsUrl: string
  /** The page the refused sign-in started from, which the second attempt keeps. */
  returnRoute: string
}) {
  const label = oauthProviderLabel(provider)
  const [ipConsent, setIpConsent] = useState(false)
  // The box is read when the press leaves, so it is locked until that start fails.
  const [leaving, setLeaving] = useState(false)

  return (
    <PublicAuthLayout
      title="Accept the terms to continue"
      description={`Signing in with ${label} sets up your account on this gateway, which needs its terms of service accepted first.`}
      footer={<PublicAuthLink to={returnRoute}>Back to sign in</PublicAuthLink>}
    >
      <div className="flex flex-col gap-3">
        {isOAuthProvider(provider) ? (
          <>
            <IpConsentCheckbox
              isSelected={ipConsent}
              onChange={setIpConsent}
              isDisabled={leaving}
            />
            <OAuthContinueRows
              providers={[provider]}
              termsAccepted
              ipConsent={ipConsent}
              returnRoute={returnRoute}
              onPendingChange={setLeaving}
            />
            <TermsNotice termsUrl={termsUrl} action="continuing" />
          </>
        ) : null}
      </div>
    </PublicAuthLayout>
  )
}
