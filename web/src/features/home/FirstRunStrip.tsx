import { Button } from "@heroui/react"
import { useNavigate } from "@tanstack/react-router"
import { Dot } from "@/design-system/indicators/Dot"
import { Section } from "@/design-system/layout/Section"
import {
  useOperatorNeedsSetup,
  useOrganizationNeedsSetup,
} from "@/features/home/firstRunSetup"
import { canManage } from "@/features/organization/roles"
import {
  useDeploymentOperator,
  useOrganizationContext,
} from "@/shared/api/organizations"

/**
 * Home's first step on a gateway with nothing to route to and nothing served:
 * add a provider. The first-request page (`features/firstRun/`) holds back in exactly
 * that state, so this is the one thing telling a fresh install what to do.
 *
 * The operator is counted on the deployment's providers, configured or
 * hosted, and offered the button that adds one; anyone else on the models
 * their workspace may call, with an owner or admin sent to the organization's
 * provider keys and anyone else told whom to ask. Each read waits for its
 * answer, so the band never flashes in on a gateway that is set up.
 */
export function FirstRunStrip() {
  const { answer } = useDeploymentOperator()
  return answer === "not-operator" ? (
    <OrganizationFirstRun />
  ) : answer === "pending" ? null : (
    <OperatorFirstRun />
  )
}

function OperatorFirstRun() {
  return useOperatorNeedsSetup() ? <GetStartedStrip /> : null
}

function OrganizationFirstRun() {
  const managesSpend = canManage(useOrganizationContext().data)
  return useOrganizationNeedsSetup() ? (
    <GetStartedStrip
      description={
        managesSpend
          ? "Add a provider key to start serving models, then create an API key and send your first request."
          : "Ask an owner or admin of this organization to add a provider key. Once models are available, you can create an API key and send a request."
      }
      action={managesSpend ? "organization-provider-key" : null}
    />
  ) : null
}

function GetStartedStrip({
  description = "Add a provider to begin serving models. Once it is configured, this page will show your gateway’s traffic, spend, and health.",
  action = "provider",
}: {
  description?: string
  /** The button, or none for a caller who may not act on it. */
  action?: "provider" | "organization-provider-key" | null
}) {
  const navigate = useNavigate()

  return (
    <Section>
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <Dot className="mt-2.5 bg-accent" />
          <div>
            <h2 className="text-display-sub">Get started with Otari</h2>
            <p className="mt-1 text-sm text-muted">{description}</p>
          </div>
        </div>
        {action === null ? null : (
          <Button
            variant="primary"
            className="shrink-0"
            onPress={() =>
              navigate({
                to:
                  // Only an operator is offered "provider" (`FirstRunStrip`), so
                  // it goes to the deployment's own providers.
                  action === "provider"
                    ? "/admin/hosted-providers"
                    : "/organization/provider-keys",
              })
            }
          >
            {action === "provider"
              ? "Add your first provider"
              : "Add a provider key"}
          </Button>
        )}
      </div>
    </Section>
  )
}
