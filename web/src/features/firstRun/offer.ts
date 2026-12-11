/**
 * Who is offered the full-page first request, and which journey. It is the
 * gateway's only first-request onboarding: nothing else opens over the dashboard.
 *
 * Only on the pages the dashboard opens on (Activity and Traces), only while
 * no workspace the person can read has served a request (so an organization
 * already in use opens a new, empty workspace on its dashboard), and only to
 * someone the server says the guide is on for (`experience_eligible`: it is on
 * for the deployment, nobody dismissed it, no request has succeeded in the
 * workspace) who has a model to call:
 *
 * - **The deployment's operator**, with no provider yet in a browser that has
 *   not been through it (`welcomeAnswer.ts`, which the e2e suite also writes):
 *   the welcome, then where the models come from. With a provider (the
 *   deployment's own or one of the organization's provider keys, which an
 *   import stores), in any browser: the fork, so someone who left the provider
 *   key for later and added one lands on the first request.
 * - **Anyone else who may make an API key**: an owner or admin starts at the
 *   fork, someone added to the workspace at whose workspace it is.
 *
 * A viewer, and anyone who cannot make a key, is offered nothing, and so is
 * anyone who left Import from OpenRouter for Activity this session
 * (`resume.ts`).
 */

import type { OrganizationContext } from "@/client"
import { canManageWorkspace } from "@/features/organization/roles"
import { useWelcomeAnswer } from "@/features/welcome/welcomeAnswer"
import { useWatchedActivation } from "@/shared/api/activation"
import { useHostedProviders } from "@/shared/api/hostedProviders"
import { useModels } from "@/shared/api/models"
import {
  useDeploymentOperator,
  useOrganizationContext,
  useOrgProviderKeys,
  useProviderKeyEncryption,
} from "@/shared/api/organizations"
import { useProviders } from "@/shared/api/providers"
import { useOrganizationHasRequests } from "@/shared/api/usage"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { remembers } from "./phoneHandoff"
import { isFirstRunHeld } from "./resume"
import { useIsPhone } from "./useIsPhone"

/** Activity and Traces' views, where the dashboard opens. */
const GUIDE_PATHS = ["/", "/traces", "/requests"]

export function isGuidePath(pathname: string): boolean {
  return GUIDE_PATHS.some(
    (path) =>
      pathname === path || (path !== "/" && pathname.startsWith(`${path}/`)),
  )
}

export type Journey = "operator" | "owner" | "member"

/**
 * Whether this person may make an API key here. A viewer may not, in the
 * organization or in the workspace.
 */
export function canMakeKeys(
  context: OrganizationContext | undefined,
  workspaceRole: string | undefined,
): boolean {
  return (
    context !== undefined &&
    context.role !== "viewer" &&
    workspaceRole !== undefined &&
    workspaceRole !== "viewer"
  )
}

export function useFirstRunOffer(pathname: string): {
  workspaceId: string | undefined
  journey: Journey | undefined
  isOffered: boolean
  /** Whether the gateway already had a provider when the offer was decided. */
  hasProvider: boolean
} {
  const { answer } = useDeploymentOperator()
  const context = useOrganizationContext().data
  const canStoreKey = useProviderKeyEncryption()
  const { selected } = useSelectedWorkspace()
  const workspaceId = selected?.workspace_id
  const isPhone = useIsPhone()
  // Live: the gate holds the page open across what it writes, and weighs this
  // again only once the page has handed the dashboard back.
  const isNewBrowser = useWelcomeAnswer() === null
  // A phone that left the flow for the session keeps the dashboard for it
  // (`phoneHandoff.ts`); the flow itself was not retired.
  const isLaterOnPhone =
    isPhone && workspaceId !== undefined && remembers("later", workspaceId)
  const isCandidate =
    isGuidePath(pathname) &&
    workspaceId !== undefined &&
    !isLaterOnPhone &&
    !isFirstRunHeld(workspaceId)

  const isOperator = isCandidate && answer === "operator"
  const makesKeys =
    isCandidate &&
    answer === "not-operator" &&
    canMakeKeys(context, selected?.role)

  // Read once to decide; the page polls while it waits for a request.
  const activation = useWatchedActivation(
    workspaceId,
    isOperator || makesKeys,
    false,
  )
  const providers = useProviders(isOperator)
  const hosted = useHostedProviders(isOperator)
  const models = useModels(isOperator || makesKeys, workspaceId)
  const hasModels = (models.data?.data?.length ?? 0) > 0
  const isEligible =
    activation.data?.experience_eligible === true &&
    activation.data.status !== "activated"
  // Only once the guide could be offered: the organization's keys are a full
  // list, and nobody past the guide needs them read for it.
  const orgKeys = useOrgProviderKeys(isOperator && isEligible)
  const mightSend = makesKeys && isEligible && hasModels
  const { hasRequests } = useOrganizationHasRequests(
    workspaceId,
    mightSend || (isOperator && isEligible),
  )

  // A failed read leaves the state unknown, and an unknown gateway is not
  // greeted: the dashboard's own band says what is wrong.
  // The organization's own keys are a manager's read: one that is refused
  // counts as none rather than holding the decision.
  const providersKnown =
    providers.isSuccess &&
    hosted.isSuccess &&
    (orgKeys.isSuccess || orgKeys.isError)
  const hasProvider =
    (providers.data?.providers?.length ?? 0) > 0 ||
    (hosted.data?.data?.length ?? 0) > 0 ||
    (orgKeys.data ?? []).some((key) => !key.archived_at && key.usable)
  const operatorOffered =
    isOperator &&
    providersKnown &&
    isEligible &&
    hasRequests === false &&
    (hasProvider ? hasModels : isNewBrowser && canStoreKey)
  const otherOffered = mightSend && hasRequests === false
  const isManager = canManageWorkspace(context, selected?.role)

  return {
    workspaceId,
    journey: operatorOffered
      ? "operator"
      : otherOffered
        ? isManager
          ? "owner"
          : "member"
        : undefined,
    isOffered: operatorOffered || otherOffered,
    hasProvider,
  }
}
