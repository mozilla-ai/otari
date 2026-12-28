import { InfoBanner } from "@/design-system/feedback/InfoBanner"

/**
 * Why adding a provider is disabled: the server has no `OTARI_SECRET_KEY` to
 * encrypt a stored key with.
 *
 * The caller decides when it shows, from the organization context, and only on a
 * context that answered: a failed read is not evidence the key is unset.
 */
export function SecretKeyMissingBanner() {
  return (
    <InfoBanner tone="warning">
      <span className="text-mono-caption text-foreground">
        OTARI_SECRET_KEY
      </span>{" "}
      is not set, so provider keys can&rsquo;t be encrypted at rest and adding
      providers from the dashboard is disabled. Set it on the server and restart
      to add providers here. Providers defined in{" "}
      <span className="text-mono-caption">config.yml</span> keep working without
      it.
    </InfoBanner>
  )
}
