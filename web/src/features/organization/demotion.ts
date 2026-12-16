/**
 * What taking the owner or admin role from someone does to them, as the
 * confirmation says it before the change.
 */

import type { MembershipRole, OrganizationMember, Workspace } from "@/client"
import { listNames } from "@/features/organization/roles"

type Placement = NonNullable<OrganizationMember["workspaces"]>[number]

/**
 * One sentence group per thing the server does (`_tell_listener_workspaces_lost`).
 * Only the deployment's operator can list someone else's keys, so nothing here
 * says there are any.
 */
export function demotionWarnings({
  role,
  placements,
  workspaces,
}: {
  role: MembershipRole
  /** The workspaces they were added to by name. */
  placements: readonly Pick<
    Placement,
    "workspace_id" | "workspace_name" | "role"
  >[]
  workspaces: readonly Pick<Workspace, "id" | "name">[] | undefined
}): string[] {
  const added = new Set(placements.map((one) => one.workspace_id))
  const lost = workspaces
    ?.filter((one) => !added.has(one.id))
    .map((one) => one.name)
  const selfMade = placements
    .filter((one) => role === "viewer" || one.role === "viewer")
    .map((one) => one.workspace_name)

  const warnings: string[] = []
  if (lost === undefined) {
    warnings.push(
      "They lose every workspace they were not added to by name. Any API keys they have there stop working, and giving the role back does not turn those keys on again.",
    )
  } else if (lost.length > 0) {
    warnings.push(
      `They lose ${listNames(lost)}, which they reach only through this role. Any API keys they have there stop working, and giving the role back does not turn those keys on again.`,
      `To let them keep ${lost.length === 1 ? "it" : "one"}, cancel and add them to it in Edit member first.`,
    )
  } else {
    warnings.push(
      "They were added to every workspace by name, so they stay in all of them.",
    )
  }
  if (selfMade.length > 0) {
    warnings.push(
      `Any API keys they created for themselves in ${listNames(selfMade)} stop working, and they can turn those back on if they get a higher role again. Keys from before Otari recorded who made them keep working.`,
    )
  }
  return warnings
}
