/**
 * Who is offered the full-page first request, and which journey.
 *
 * Only on the pages the dashboard's own guide opens on (Home and Sessions), in
 * a browser that has not been through the first run (`welcomeAnswer.ts`, which
 * the e2e suite also writes to keep it out of the way):
 *
 * - **The deployment's operator**, while the gateway has no provider (the
 *   welcome, then where the models come from), or has one and the workspace has
 *   never served a request (the fork, as the sheet used to).
 * - **Someone added to a workspace**, who does not manage it, while the
 *   workspace has never served a request and they may make an API key.
 *
 * Anyone else, an organization's owner or admin who is not the operator
 * included, keeps the first-request sheet on Home.
 */

import { useState } from "react"
import type { OrganizationContext } from "@/client"
import { canManageWorkspace } from "@/features/organization/roles"
import { readWelcomeAnswer } from "@/features/welcome/welcomeAnswer"
import { useWatchedActivation } from "@/shared/api/activation"
import { useHostedProviders } from "@/shared/api/hostedProviders"
import { useModels } from "@/shared/api/models"
import {
  useDeploymentOperator,
  useOrganizationContext,
  useProviderKeyEncryption,
} from "@/shared/api/organizations"
import { useProviders } from "@/shared/api/providers"
import { useWorkspaceHasRequests } from "@/shared/api/usage"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { remembers } from "./phoneHandoff"
import { useIsPhone } from "./useIsPhone"

/** Home and Sessions' two views, where the dashboard's own guide opens. */
const GUIDE_PATHS = ["/", "/sessions", "/requests"]

export function isGuidePath(pathname: string): boolean {
  return GUIDE_PATHS.some(
    (path) =>
      pathname === path || (path !== "/" && pathname.startsWith(`${path}/`)),
  )
}

export type Journey = "operator" | "member"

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
  // Read before anything is fetched, so a browser that went through it asks nothing.
  const [isNewBrowser] = useState(() => readWelcomeAnswer() === null)
  // A phone that left the flow for now keeps the dashboard for the rest of the
  // session; the flow itself was not retired (`phoneHandoff.ts`).
  const isLaterOnPhone =
    isPhone && workspaceId !== undefined && remembers("later", workspaceId)
  const isCandidate =
    isNewBrowser &&
    isGuidePath(pathname) &&
    workspaceId !== undefined &&
    !isLaterOnPhone

  const isOperator = isCandidate && answer === "operator" && canStoreKey
  const isMember =
    isCandidate &&
    answer === "not-operator" &&
    context !== undefined &&
    !canManageWorkspace(context, selected?.role) &&
    canMakeKeys(context, selected?.role)

  // Read once to decide; the page polls while it waits for a request.
  const activation = useWatchedActivation(
    workspaceId,
    isOperator || isMember,
    false,
  )
  const providers = useProviders(isOperator)
  const hosted = useHostedProviders(isOperator)
  const models = useModels(isOperator || isMember, workspaceId)
  const mightSend =
    isMember &&
    activation.data?.experience_eligible === true &&
    activation.data.status !== "activated" &&
    (models.data?.data?.length ?? 0) > 0
  const { hasRequests } = useWorkspaceHasRequests(workspaceId, mightSend)

  // A failed read leaves the state unknown, and an unknown gateway is not
  // greeted: the dashboard's own band says what is wrong.
  const providersKnown = providers.isSuccess && hosted.isSuccess
  const hasProvider =
    (providers.data?.providers?.length ?? 0) > 0 ||
    (hosted.data?.data?.length ?? 0) > 0
  // The guide's own answer: off for the deployment, dismissed, or already
  // activated, and the page has nothing to hand out.
  const operatorOffered =
    isOperator &&
    providersKnown &&
    activation.data?.experience_eligible === true &&
    activation.data.status !== "activated" &&
    (!hasProvider || (models.data?.data?.length ?? 0) > 0)
  const memberOffered = mightSend && hasRequests === false

  return {
    workspaceId,
    journey: operatorOffered
      ? "operator"
      : memberOffered
        ? "member"
        : undefined,
    isOffered: operatorOffered || memberOffered,
    hasProvider,
  }
}
