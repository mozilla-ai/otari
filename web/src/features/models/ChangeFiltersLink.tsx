import { Link } from "@tanstack/react-router"

import { canManage } from "@/features/organization/roles"
import { useOrganizationContext } from "@/shared/api/organizations"

const CLASS_NAME = "text-link underline hover:text-link-hover"

/** To where the filters are set: a workspace's own tab where its lists are the ones at work. */
export function ChangeFiltersLink({ workspaceId }: { workspaceId?: string }) {
  const context = useOrganizationContext()
  // Only an owner or admin can open the organization's page.
  if (workspaceId === undefined && !canManage(context.data)) return null
  return workspaceId === undefined ? (
    <Link to="/organization/provider-access" className={CLASS_NAME}>
      Change filters
    </Link>
  ) : (
    <Link
      to="/workspaces/$workspaceId"
      params={{ workspaceId }}
      search={{ tab: "providers" }}
      className={CLASS_NAME}
    >
      Change filters
    </Link>
  )
}
