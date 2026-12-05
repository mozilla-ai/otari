import { Navigate } from "@tanstack/react-router"

import { PageIntro } from "@/design-system/layout/PageIntro"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { useViewWorkspaceFilter } from "@/features/observe/viewWorkspace"
import { RouterSavingsPage } from "@/features/routerSavings/RouterSavingsPage"
import { useSurfaces } from "@/shared/hooks/useDeployment"
import { RoutingTabs, SAVINGS_PATH } from "./RoutingTabs"

/** Router savings as a view of Routing, under its title and tab row. */
export function RouterSavingsView() {
  const hasSurface = useSurfaces()
  const workspaceFilter = useViewWorkspaceFilter()
  if (!hasSurface("subagent_savings")) return <Navigate to="/routing" replace />
  return (
    <div className="flex min-w-0 flex-col gap-6">
      <PageIntro
        title="Routing"
        action={
          workspaceFilter ? (
            <FilterSelect ariaLabel="Workspace" {...workspaceFilter} />
          ) : undefined
        }
      />
      <RoutingTabs current={SAVINGS_PATH} />
      <RouterSavingsPage />
    </div>
  )
}
