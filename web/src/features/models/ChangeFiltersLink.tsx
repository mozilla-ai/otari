import { Link } from "@tanstack/react-router"

const CLASS_NAME = "text-link underline hover:text-link-hover"

/** To where the filters are set: a workspace's own tab where its lists are the ones at work. */
export function ChangeFiltersLink({ workspaceId }: { workspaceId?: string }) {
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
