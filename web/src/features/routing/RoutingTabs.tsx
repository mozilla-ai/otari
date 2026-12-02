import { useSearch } from "@tanstack/react-router"

import { ViewTabs } from "@/shared/components/ViewTabs"
import type { DashboardSearch } from "@/shared/helpers/search"
import { useSurfaces } from "@/shared/hooks/useDeployment"

export const SAVINGS_PATH = "/router-savings"

/**
 * Routing's views: its policies, and what the subagent router saved. None
 * where the deployment does not serve the savings, since one tab is no choice.
 * A workspace a link named travels between them, as it does on Traces.
 */
export function RoutingTabs({ current }: { current: string }) {
  const hasSurface = useSurfaces()
  const workspace = useSearch({
    strict: false,
    select: (search: DashboardSearch) => search.workspace,
  })
  if (!hasSurface("subagent_savings")) return null
  const search = workspace === undefined ? undefined : { workspace }
  return (
    <ViewTabs
      label="Routing views"
      tabs={[
        { to: "/routing", label: "Policies", search },
        { to: SAVINGS_PATH, label: "Savings", search },
      ]}
      current={current}
    />
  )
}
