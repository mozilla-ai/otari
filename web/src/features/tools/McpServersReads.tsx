import { PAGE_SIZE_OPTIONS } from "@/design-system/data/TablePagination"
import { canManageWorkspace } from "@/features/organization/roles"
import { useMcpServerRequests } from "@/shared/api/mcpServerRequests"
import { useOrganizationContext } from "@/shared/api/organizations"
import {
  useMyMcpConnections,
  useWorkspaceMcpServerLogos,
  useWorkspaceMcpServers,
} from "@/shared/api/tools"
import { useWorkspace } from "@/shared/api/workspaces"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

/** What MCP servers opens on. */
export default function McpServersReads() {
  const { selected } = useSelectedWorkspace()
  const context = useOrganizationContext().data
  const workspaceId = selected?.workspace_id ?? null
  const manages = canManageWorkspace(context, selected?.role)
  useWorkspaceMcpServers(workspaceId)
  useMyMcpConnections(workspaceId)
  useWorkspaceMcpServerLogos(workspaceId)
  useWorkspace(workspaceId, manages)
  useMcpServerRequests(
    workspaceId ?? "",
    { page: 0, pageSize: PAGE_SIZE_OPTIONS[0] },
    manages && workspaceId !== null,
  )
  return null
}
