import { useIsOrganizationManager } from "@/features/organization/access"
import { useWorkspaceToolState } from "@/features/tools/useWorkspaceToolState"
import {
  useTools,
  useWorkspaceCodeExecutionPolicy,
  useWorkspaceWebSearchConfig,
} from "@/shared/api/tools"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

/** What Tools opens on. */
export default function ToolsReads() {
  const { selected } = useSelectedWorkspace()
  const isManager = useIsOrganizationManager()
  const managedId = isManager ? (selected?.workspace_id ?? null) : null
  useTools()
  useWorkspaceWebSearchConfig(managedId)
  useWorkspaceCodeExecutionPolicy(managedId)
  useWorkspaceToolState()
  return null
}
