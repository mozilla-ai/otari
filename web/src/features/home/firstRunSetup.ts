import { useMemo } from "react"
import { useHostedProviders } from "@/shared/api/hostedProviders"
import { useModels } from "@/shared/api/models"
import { useProviders } from "@/shared/api/providers"
import { useUsageLogs } from "@/shared/api/usage"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

/**
 * Whether anything has been served in the selected workspace: imported OTLP
 * usage lands in the usage tables through a budget-exempt key and no provider
 * config, so "nothing to route to" alone does not mean "nothing has
 * happened". Asked only while that is in doubt.
 */
function useHasAnyUsage(enabled: boolean) {
  const { selected: workspace } = useSelectedWorkspace()
  const filters = useMemo(
    () => ({ workspace_id: workspace?.workspace_id }),
    [workspace],
  )
  const logs = useUsageLogs(filters, 0, 1, enabled)
  return {
    isKnown: logs.isSuccess,
    hasUsage: (logs.data?.length ?? 0) > 0,
  }
}

/** Whether an operator's gateway has no provider and has served nothing. */
export function useOperatorNeedsSetup(): boolean {
  const providers = useProviders()
  const hosted = useHostedProviders()
  // A failed providers query leaves the setup state unknown, so it stays
  // quiet. A failed hosted read counts none rather than blocking the band.
  const providerCount = providers.isSuccess
    ? providers.data.providers.length + (hosted.data?.data?.length ?? 0)
    : 0
  const needsSetup = providers.isSuccess && providerCount === 0
  const usage = useHasAnyUsage(needsSetup)
  return needsSetup && usage.isKnown && !usage.hasUsage
}

/** Whether the selected workspace has no model to call and has served nothing. */
export function useOrganizationNeedsSetup(): boolean {
  const { selected } = useSelectedWorkspace()
  const scope = selected?.workspace_id
  // What this caller could route a request to. Not asked until a workspace is
  // selected, since the band is about one.
  const models = useModels(scope !== undefined, scope)
  const hasNoModels = models.isSuccess && models.data.data.length === 0
  const usage = useHasAnyUsage(hasNoModels)
  return hasNoModels && usage.isKnown && !usage.hasUsage
}
