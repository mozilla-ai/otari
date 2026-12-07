import { canManage } from "@/features/organization/roles"
import {
  useDeploymentOperator,
  useOrganizationContext,
} from "@/shared/api/organizations"
import { useAliases, useRoutingPolicies } from "@/shared/api/routing"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

import { aliasAsRow, type RoutingRow } from "./policyModel"

/**
 * The policies and aliases in force in the selected workspace, and what the
 * caller may do with them, for the list and for a policy's own page.
 *
 * Resolution is workspace-keyed, so a stored policy belongs on its
 * workspace's page. Which surface answers depends on who is signed in: an
 * operator reads the deployment-wide pair, anyone else the tenant-scoped one.
 * Config-file entries have no workspace and are listed in every one.
 */
export function useRoutingRows() {
  const organization = useOrganizationContext()
  const { isOperator, isSettled: isContextSettled } = useDeploymentOperator()
  // Null only for a caller in no workspace, who has nowhere to write.
  const { selected, isSettled: isWorkspaceSettled } = useSelectedWorkspace()
  const workspaceId = selected?.workspace_id
  const policies = useRoutingPolicies(workspaceId)
  const aliases = useAliases(workspaceId)
  // Where a create lands. A write to an existing row uses the row's own
  // workspace instead, so a list refetched mid-switch cannot move a row.
  //
  // A deployment-wide write is confined to the organization the operator acts
  // in, and a membership is not a workspace: a caller who operates the
  // deployment without belonging to any workspace still writes into the
  // organization's default one, which is where the route lands a write that
  // names none, so their create names none and is null as before. Only a
  // manager without a workspace has nowhere to write.
  const writeWorkspaceId = workspaceId ?? (isOperator ? "" : null)
  const canEdit =
    isOperator || (canManage(organization.data) && writeWorkspaceId !== null)

  // Listed together: an alias is the one-target case of a policy.
  const rows: RoutingRow[] = [
    ...(policies.data ?? []).map((policy) => ({
      ...policy,
      kind: "policy" as const,
    })),
    ...(aliases.data ?? []).map(aliasAsRow),
  ].sort(
    (a, b) =>
      a.name.localeCompare(b.name) ||
      (a.user_id ?? "").localeCompare(b.user_id ?? ""),
  )

  return {
    rows,
    // Until the context settles neither list has been asked, and an empty
    // table would read as "no policies" rather than "not yet".
    isLoading: !isContextSettled || policies.isLoading || aliases.isLoading,
    // A row missing from a list being refetched may be one just renamed into it.
    isFetching: policies.isFetching || aliases.isFetching,
    error: policies.error ?? aliases.error,
    isOperator,
    canEdit,
    /** Whether `canEdit` is the caller's answer yet, rather than a guess. */
    isCallerKnown: isContextSettled && isWorkspaceSettled,
    writeWorkspaceId,
  }
}
