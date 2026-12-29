import { useDeployment } from "@/shared/hooks/useDeployment"

/**
 * The line under a way in that says pressing it accepts the published terms.
 *
 * A notice rather than a checkbox: it names the action ("By signing up"), sits
 * next to the buttons it covers, and links the documents, which is what makes
 * the press an acceptance. The privacy policy is linked to be read, not agreed
 * to, because the account's data is processed to run the service the terms
 * describe and does not rest on consent.
 *
 * Rendered only where the bootstrap carries a `terms_url`; callers send
 * `terms_accepted` exactly when it renders.
 */
export function TermsNotice({
  termsUrl,
  action,
}: {
  termsUrl: string
  /** Gerund naming the press the notice covers, as in "signing up". */
  action: string
}) {
  const { privacy_url } = useDeployment()
  return (
    <p className="text-center text-caption text-pretty">
      By {action}, you agree to the{" "}
      <TermsLink href={termsUrl}>Terms of Service</TermsLink>.
      {privacy_url ? (
        <>
          {" See how we handle your data in the "}
          <TermsLink href={privacy_url}>Privacy Policy</TermsLink>.
        </>
      ) : null}
    </p>
  )
}

function TermsLink({ href, children }: { href: string; children: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="font-medium whitespace-nowrap text-link underline underline-offset-2 hover:text-link-hover"
    >
      {children}
    </a>
  )
}
