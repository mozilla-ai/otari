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
  from,
  role,
  placements,
  workspaces,
}: {
  /** The owner or admin role being taken away. */
  from: string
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
  const keysOff = `Any API keys they have there will stop working. Restoring the ${ROLE_WORD[from] ?? "previous"} role will not turn those keys back on.`

  const warnings: string[] = []
  if (lost === undefined) {
    warnings.push(
      `They will lose access to every workspace they were not added to by name. ${keysOff}`,
    )
  } else if (lost.length > 0) {
    warnings.push(
      `They will lose access to ${listNames(lost)}. ${keysOff}`,
      lost.length === 1
        ? `To keep their access, cancel and add them to ${lost[0]} under Edit member first.`
        : "To keep their access to any of these, cancel and add them to those workspaces under Edit member first.",
    )
  } else if (workspaces && workspaces.length > 0) {
    warnings.push(
      "They were added to every workspace by name, so they keep access to all of them.",
    )
  }
  if (selfMade.length > 0) {
    warnings.push(
      `Any API keys they created for themselves in ${listNames(selfMade)} will stop working. They can turn those keys back on if they get a higher role again. Their keys there from before Otari recorded who made them will keep working.`,
    )
  }
  return warnings
}

const ROLE_WORD: Readonly<Record<string, string>> = {
  owner: "Owner",
  admin: "Admin",
}
