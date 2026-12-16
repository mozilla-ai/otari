import { Checkbox } from "@/design-system/forms/Checkbox"
import { providerDisplayName } from "@/shared/helpers/providers"
import { useDeployment } from "@/shared/hooks/useDeployment"

/**
 * The optional agreement that the deployment stores the person's IP address,
 * which the providers in `ip_consent_providers` need before they serve the
 * person's own keys and sessions.
 *
 * Unchecked until the person checks it, and never required: a way in works the
 * same without it, and the address is stored only when it is checked. Renders
 * nothing where the deployment lists no provider, and callers send
 * `ip_consent` only when it is checked.
 */
export function IpConsentCheckbox({
  isSelected,
  onChange,
  isDisabled = false,
}: {
  isSelected: boolean
  onChange: (isSelected: boolean) => void
  isDisabled?: boolean
}) {
  const label = useIpConsentLabel()
  if (label === null) {
    return null
  }
  return (
    <Checkbox
      isSelected={isSelected}
      onChange={onChange}
      isDisabled={isDisabled}
    >
      <span className="text-caption text-pretty">{label}</span>
    </Checkbox>
  )
}

/** The checkbox's sentence, or null where the deployment names no provider for it. */
export function useIpConsentLabel(): string | null {
  const { ip_consent_providers } = useDeployment()
  if (ip_consent_providers.length === 0) {
    return null
  }
  const names = new Intl.ListFormat("en-US", { type: "conjunction" }).format(
    ip_consent_providers.map(providerDisplayName),
  )
  return `To use ${names} models, I agree that this service stores my IP address and the country it comes from.`
}
