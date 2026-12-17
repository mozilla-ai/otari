import type { ReactNode } from "react"

import { Button } from "@/design-system/actions/Button"
import { Dot } from "@/design-system/indicators/Dot"
import { Section } from "@/design-system/layout/Section"
import { PlatformConnect } from "@/features/providers/PlatformConnect"
import { OWN_KEYS, useWelcomeAnswer } from "@/features/welcome/welcomeAnswer"
import { API_ROOT } from "@/shared/api/client"
import { welcomeGuideLink } from "@/shared/helpers/docs"
import { resolveSnippetBaseUrl } from "@/shared/helpers/requestSnippets"
import { useDeployment } from "@/shared/hooks/useDeployment"

function Step({
  n,
  title,
  children,
}: {
  n: number
  title: string
  children: ReactNode
}) {
  return (
    <li className="flex gap-3">
      <span className="flex h-6 w-6 shrink-0 items-center justify-center bg-primary-subtle text-xs font-semibold text-primary-subtle-foreground">
        {n}
      </span>
      <div className="text-sm">
        <div className="font-medium text-foreground">{title}</div>
        <div className="text-muted">{children}</div>
      </div>
    </li>
  )
}

// Shown on first run (no provider configured yet). It disappears the moment a
// provider exists, so it is a nudge to the first key, not a permanent banner.
// An operator who told the welcome they bring their own keys is not offered
// otari.ai here again; the page header still offers it.
export function OnboardingPanel({
  onAddProvider,
  needsPricing,
  onEnablePricing,
  isEnabling,
  secretKeyConfigured,
  onConnected,
}: {
  onAddProvider: () => void
  needsPricing: boolean
  onEnablePricing: () => void
  isEnabling: boolean
  secretKeyConfigured: boolean
  /** Called when otari.ai approves a connection started here. */
  onConnected?: () => void
}) {
  const deployment = useDeployment()
  const { href } = welcomeGuideLink(deployment)
  const answeredOwnKeys = useWelcomeAnswer() === OWN_KEYS
  const baseUrl = `${resolveSnippetBaseUrl()}${API_ROOT}`
  const offersConnect = deployment.platform_connect && !answeredOwnKeys
  const addProvider = (
    // Disabled at 0.4 rather than hidden. Blocked is not the same as
    // empty: an operator whose server has no secret key has to see the
    // action they are being denied, or the page reads as though adding a
    // provider is not a thing this product does.
    <Button
      variant="primary"
      className="min-h-11 md:min-h-9"
      isDisabled={!secretKeyConfigured}
      onPress={onAddProvider}
    >
      Add your first provider
    </Button>
  )
  return (
    <Section
      className="border-y border-border py-5"
      contentClassName="flex flex-col gap-4"
    >
      <div className="flex items-start gap-3">
        <Dot className="mt-2.5 bg-accent" />
        <div>
          <h2 className="text-display-sub">Welcome to Otari</h2>
          <p className="mt-1 text-sm text-muted">
            {offersConnect
              ? "You are signed in. Connect otari.ai or add a provider of your own to start serving models."
              : "You are signed in. Add a provider to start serving models: three quick steps."}
          </p>
        </div>
      </div>
      <ol className="flex flex-col gap-3">
        <Step n={1} title="Add a provider">
          Enter a provider name (like <code>openai</code>) and its API key. Keys
          are encrypted at rest.
        </Step>
        <Step n={2} title="Test the connection">
          Use <strong>Test</strong> on the provider row to confirm the key works
          and see how many models it serves.
        </Step>
        <Step n={3} title="Send your first request">
          Once a provider exists, <strong>Activity</strong> opens a page that
          hands you an API key and the call to make. You can also create a key
          on <strong>API keys</strong>. Point an OpenAI client at{" "}
          <code>{baseUrl}</code> with the key. See the{" "}
          {/* /welcome is served by the gateway itself, not by a client route, so this
                stays a plain path anchor: a router Link would stay inside the dashboard, whose
                catch-all route answers it with the not-found page. It leaves the SPA, so open a
                new tab and the operator keeps the dashboard (as the guide's links do).
                Where the deployment configures docs_url, the href is that instead. */}
          <a
            href={href}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-link hover:text-link-hover"
          >
            quickstart
          </a>
          .
        </Step>
      </ol>
      {needsPricing ? (
        <p className="text-sm text-muted">
          Tip: <code>require_pricing</code> is on, so requests are rejected
          until pricing is set.{" "}
          <button
            type="button"
            className="font-medium text-link hover:text-link-hover disabled:opacity-(--disabled-opacity)"
            disabled={isEnabling}
            onClick={onEnablePricing}
          >
            Enable default pricing
          </button>{" "}
          to meter new models with public rates.
        </p>
      ) : null}
      {offersConnect ? (
        // Two ways to the first model, side by side and neither ahead of the
        // other: the same button, and nothing chosen for the operator.
        <div className="grid gap-4 md:grid-cols-2">
          <div className="border border-border p-4">
            {secretKeyConfigured ? (
              <PlatformConnect onConnected={onConnected} />
            ) : (
              <p className="text-sm text-muted">
                Connecting otari.ai stores a key, which needs{" "}
                <code>OTARI_SECRET_KEY</code> set on the server.
              </p>
            )}
          </div>
          <div className="flex flex-col gap-3 border border-border p-4">
            <div>
              <h3 className="text-title">Bring your own provider</h3>
              <p className="mt-1 text-sm text-muted">
                Use a key you already hold with a provider. Requests go straight
                from this gateway to that provider.
              </p>
            </div>
            <div>{addProvider}</div>
          </div>
        </div>
      ) : (
        <div>{addProvider}</div>
      )}
    </Section>
  )
}
