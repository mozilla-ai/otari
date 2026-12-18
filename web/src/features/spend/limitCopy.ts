import type { LimitTarget } from "@/features/spend/limits"

/** Which organization owners and admins a workspace's default limit reaches. */
export const DEFAULT_LIMIT_REACH =
  "Organization owners and admins have the limit only where this workspace is ticked for them in Edit member, on Members & roles. It starts ticked for whoever created it."

/** The dialog that changes a workspace's default limit, by its title and what it says under it. */
export const defaultLimitTitle = (workspace: string): string =>
  `Default limit for each person added to ${workspace}`
export const DEFAULT_LIMIT_DESCRIPTION = `Each person gets the full amount, people added later included. ${DEFAULT_LIMIT_REACH}`

/** What the limit dialog says about who a limit lands on, as Home words it. */
export function limitDialogCopy(target: LimitTarget): {
  title: string
  description: string
} {
  return {
    title:
      target.scope === "organization"
        ? `Spend limit for all of ${target.name}`
        : `Spend limit on ${target.name}`,
    description:
      target.scope === "org_member"
        ? "Applies to everything they spend, whichever workspace or key it goes through."
        : target.scope === "api_token"
          ? "Applies to this key alone, on top of its owner’s limit."
          : target.scope === "workspace"
            ? "Applies to everyone and every key in the workspace, together."
            : "Applies to every workspace, person and key, together.",
  }
}
