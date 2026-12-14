import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { apiFetch } from "@/shared/api/client"
import {
  CATALOG,
  MODEL_ACCESS,
  MODELS,
  NO_RETRY,
  workspaceMeta,
} from "@/shared/api/queryKeys"

/**
 * How callers in a workspace may reach one offering: by naming it (`direct`),
 * or only through a policy that declares it (`policy_only`).
 */
export type ModelAccessMode = "direct" | "policy_only"

/** One offering's rule, and the policies authorized to use it. */
export interface ModelAccessEntry {
  selector: string
  access: ModelAccessMode
  /** Every policy of the workspace that may reach it while `policy_only`. */
  allowed_policies: string[]
}

export interface ModelAccessResponse {
  models: ModelAccessEntry[]
}

export interface ModelAccessUpdate {
  models: { selector: string; access: ModelAccessMode }[]
}

/**
 * Which management surface answers, which is `useRoutingScope`'s choice made
 * for one policy: an operator's deployment-wide route, where the workspace is
 * optional and defaults to the deployment's own, or the tenant's route, where
 * the workspace is named.
 */
export interface ModelAccessScope {
  isDeploymentWide: boolean
  workspaceId: string | null
}

function modelAccessPath(
  name: string,
  { isDeploymentWide, workspaceId }: ModelAccessScope,
): string {
  const workspace =
    workspaceId === null
      ? ""
      : `?workspace_id=${encodeURIComponent(workspaceId)}`
  const base = isDeploymentWide
    ? "/routing/policies"
    : "/organizations/me/routing-policies"
  return `${base}/${encodeURIComponent(name)}/model-access${workspace}`
}

function modelAccessKey(name: string, scope: ModelAccessScope) {
  return [
    MODEL_ACCESS,
    scope.isDeploymentWide ? "deployment" : "organization",
    scope.workspaceId ?? "",
    name,
  ]
}

/** Whether `scope` names everything its surface needs to be asked. */
function isAskable({ isDeploymentWide, workspaceId }: ModelAccessScope) {
  return isDeploymentWide || workspaceId !== null
}

/**
 * The offerings a workspace-wide stored policy may reserve, as stored.
 *
 * Never served from cache as fresh: it is the restriction itself, and an admin
 * deciding what to change must read what is in force, not what was.
 */
export function useModelAccess(
  name: string,
  scope: ModelAccessScope,
  enabled = true,
) {
  return useQuery({
    ...NO_RETRY,
    queryKey: modelAccessKey(name, scope),
    meta: workspaceMeta(scope.workspaceId),
    queryFn: ({ signal }) =>
      apiFetch<ModelAccessResponse>(modelAccessPath(name, scope), { signal }),
    staleTime: 0,
    enabled: enabled && isAskable(scope),
  })
}

/**
 * Replace the rules for a policy's offerings, all in one write so they take
 * effect together.
 */
export function useSetModelAccess() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      name,
      scope,
      body,
    }: {
      name: string
      scope: ModelAccessScope
      body: ModelAccessUpdate
    }) =>
      apiFetch<ModelAccessResponse>(modelAccessPath(name, scope), {
        method: "PUT",
        body: JSON.stringify(body),
      }),
    onSuccess: (data, { name, scope }) => {
      // Seeded so the section reads the saved rules before the refetch lands.
      queryClient.setQueryData(modelAccessKey(name, scope), data)
      // Every policy's view, since `allowed_policies` is shared, and what
      // callers may list and call.
      void queryClient.invalidateQueries({ queryKey: [MODEL_ACCESS] })
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
    },
  })
}
