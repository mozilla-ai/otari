import type { ComponentType } from "react"
import type { NavPath } from "@/app/nav/types"
import { newActivity } from "@/features/activityDashboard/newActivity"

/**
 * Each page's own query hooks, drawing nothing. The operator's are checked by
 * `e2e/parity.instant.spec.ts`, which lists these paths too.
 */
export const PAGE_READS: Partial<
  Record<NavPath, () => Promise<{ default: ComponentType }>>
> = {
  "/": async () => {
    if (!newActivity()) return import("@/features/home/HomeReads")
    const [reads] = await Promise.all([
      import("@/features/activityDashboard/DashboardReads"),
      // Its agents' marks, which are a chunk of their own.
      import("@/shared/components/marks/BrandMarkGlyph"),
    ])
    return reads
  },
  "/traces": () => import("@/features/traces/SessionsReads"),
  "/people": () => import("@/features/people/PeopleReads"),
  "/guardrails": () => import("@/features/rules/GuardrailsReads"),
  "/routing": () => import("@/features/routing/RoutingReads"),
  "/models": () => import("@/features/models/ModelCatalogReads"),
  "/tools": () => import("@/features/tools/ToolsReads"),
  "/mcp-servers": () => import("@/features/tools/McpServersReads"),
  "/keys": () => import("@/features/keys/KeysReads"),
}
