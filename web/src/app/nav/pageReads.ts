import type { ComponentType } from "react"
import type { NavPath } from "@/app/nav/types"

/**
 * What a page reads when it opens from its row: a component that calls the
 * page's own query hooks and draws nothing, so a query key has one source.
 * `e2e/parity.instant.spec.ts` fails when a page reads something for the
 * operator that its entry does not; list a new path there too.
 */
export const PAGE_READS: Partial<
  Record<NavPath, () => Promise<{ default: ComponentType }>>
> = {
  "/": () => import("@/features/home/HomeReads"),
  "/traces": () => import("@/features/traces/SessionsReads"),
  "/people": () => import("@/features/people/PeopleReads"),
  "/guardrails": () => import("@/features/rules/GuardrailsReads"),
  "/routing": () => import("@/features/routing/RoutingReads"),
  "/models": () => import("@/features/models/ModelCatalogReads"),
  "/tools": () => import("@/features/tools/ToolsReads"),
  "/mcp-servers": () => import("@/features/tools/McpServersReads"),
  "/keys": () => import("@/features/keys/KeysReads"),
}
