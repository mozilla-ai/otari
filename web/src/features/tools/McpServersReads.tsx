import { PAGE_SIZE_OPTIONS } from "@/design-system/data/TablePagination"
import { canManageWorkspace } from "@/features/organization/roles"
import { useKeys } from "@/shared/api/apiKeys"
import {
  useMcpServerRequests,
  useMyMcpServerRequests,
} from "@/shared/api/mcpServerRequests"
import { useOrganizationContext } from "@/shared/api/organizations"
import {
  useMyMcpConnections,
  useWorkspaceMcpServerLogos,
  useWorkspaceMcpServers,
} from "@/shared/api/tools"
import { useWorkspace } from "@/shared/api/workspaces"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"

/** What MCP servers opens on. */
export default function McpServersReads() {
  const { selected } = useSelectedWorkspace()
  const context = useOrganizationContext().data
  const workspaceId = selected?.workspace_id ?? null
  const manages = canManageWorkspace(context, selected?.role)
  const servers = useWorkspaceMcpServers(workspaceId)
  // The key scope notice is drawn, and reads keys, once a server is listed.
  useKeys(workspaceId ?? undefined, (servers.data?.data.length ?? 0) > 0)
  useMyMcpConnections(workspaceId)
  useWorkspaceMcpServerLogos(workspaceId)
  useWorkspace(workspaceId, manages)
  const hasCatalog = useSurfaces()("mcp_catalog")
  useMyMcpServerRequests(workspaceId, !manages && hasCatalog)
  useMcpServerRequests(
    workspaceId,
    { page: 0, pageSize: PAGE_SIZE_OPTIONS[0] },
    manages && hasCatalog,
  )
  return null
}
