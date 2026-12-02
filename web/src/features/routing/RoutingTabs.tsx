import { ViewTabs } from "@/shared/components/ViewTabs"
import { useSurfaces } from "@/shared/hooks/useDeployment"

export const SAVINGS_PATH = "/router-savings"

/**
 * Routing's views: its policies, and what the subagent router saved. None
 * where the deployment does not serve the savings, since one tab is no choice.
 */
export function RoutingTabs({ current }: { current: string }) {
  const hasSurface = useSurfaces()
  if (!hasSurface("subagent_savings")) return null
  return (
    <ViewTabs
      label="Routing views"
      tabs={[
        { to: "/routing", label: "Policies" },
        { to: SAVINGS_PATH, label: "Savings" },
      ]}
      current={current}
    />
  )
}
