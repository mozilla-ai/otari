import type { WorkspaceMcpServer } from "@/client"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { useDeleteOrganizationMcpServer } from "@/shared/api/organizationMcpServers"
import { useToast } from "@/shared/hooks/useToast"

export function DeleteOrganizationMcpServerDialog({
  server,
  onClose,
  onDeleted,
}: {
  server: WorkspaceMcpServer
  onClose: () => void
  onDeleted?: () => void
}) {
  const remove = useDeleteOrganizationMcpServer()
  const toast = useToast()
  return (
    <ConfirmDialog
      isOpen
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      heading="Delete MCP server"
      body={`${server.name} is removed from every workspace, with its token and everyone's connection to it. Requests that still ask for it will fail.`}
      confirmLabel="Delete server"
      isPending={remove.isPending}
      error={remove.error}
      onConfirm={() => {
        remove.mutate(server.id, {
          onSuccess: () => {
            onClose()
            onDeleted?.()
            toast.show({ title: "Server deleted", description: server.name })
          },
        })
      }}
    />
  )
}
