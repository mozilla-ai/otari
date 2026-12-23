import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { WorkspaceMcpServersCard } from "@/features/tools/WorkspaceMcpServersCard"

/**
 * The selected workspace's MCP servers: a list of servers rather than one
 * service's settings, so not a `ToolsGuardrailsPage` view.
 */
export function McpServersPage() {
  return (
    <PageStack>
      <PageIntro title="MCP servers" />
      <WorkspaceMcpServersCard />
    </PageStack>
  )
}
