import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { Section } from "@/design-system/layout/Section"
import { useIpConsentLabel } from "@/features/auth/IpConsentCheckbox"
import { useSessionCaller, useUpdateIpConsent } from "@/shared/api/auth"

/**
 * The signed-in identity's consent to the deployment storing its IP address,
 * the same agreement the signup screens offer, for somebody who skipped it
 * there or wants to withdraw it.
 *
 * Absent where the deployment names no provider for the consent, unless an
 * address is still stored, which the person can always erase. Checking it
 * stores the address of that request; unchecking it erases the stored address.
 */
export function IpConsentCard() {
  const label = useIpConsentLabel()
  const caller = useSessionCaller()
  const update = useUpdateIpConsent()

  const consented = caller?.ip_consented_at != null
  if (label === null && !consented) {
    return null
  }

  return (
    <Section
      aria-labelledby="account-ip-consent-title"
      className="border-t border-border pt-6 pb-5"
      contentClassName="flex flex-col gap-4"
    >
      <h2 id="account-ip-consent-title" className="text-title">
        IP address
      </h2>

      <p className="max-w-3xl text-sm text-muted">
        Some providers serve your requests only once you agree that this service
        stores your IP address. Uncheck the box to withdraw your agreement,
        which erases the stored address and closes those providers to you again.
      </p>

      <Checkbox
        isSelected={consented}
        isDisabled={caller === undefined || update.isPending}
        onChange={(next) => update.mutate(next)}
      >
        {label ??
          "I agree that this service stores my IP address and the country it comes from."}
      </Checkbox>

      <ErrorBanner error={update.error} />
    </Section>
  )
}
