/**
 * The shapes the sidebar registry is written in.
 *
 * Deliberately the same vocabulary as `otari-ai/frontend/src/app/nav/types.ts`,
 * because that tree's pages move into this one at M5 and the two registries have
 * to compose rather than be reconciled. Two fields, two independent gates:
 * `surface` is the deployment axis and `capability` the entitlement axis, and
 * `operatorOnly` is a third that neither tree had: who is calling. See
 * ARCHITECTURE.md.
 */

import type { LinkProps } from "@tanstack/react-router"
import type { IconType } from "react-icons"

/**
 * A route the sidebar can link to.
 *
 * `LinkProps["to"]` is resolved against the generated route tree, so a path that
 * is not a real route fails to type-check at the registry rather than 404ing at
 * runtime. Stripped of the `undefined` a `Link` allows (it means "stay here"),
 * because an entry with no destination is not a destination.
 */
export type NavPath = NonNullable<LinkProps["to"]>

/** Fields every sidebar link carries. */
interface NavItemBase {
  to: NavPath
  label: string
  /**
   * A decorative glyph: a `react-icons` component, the same Feather set and the
   * same `IconType` reference `otari-ai/frontend/src/app/nav/registry.ts`
   * declares, so a destination that exists in two contexts wears the same mark.
   * The shell renders it; the registry only names it.
   */
  icon: IconType
  /**
   * What is on the page, in the words someone would look for: its headings and
   * settings. The settings search finds the page by them and shows the one that
   * matched, so name only what the page always has.
   */
  holds?: readonly string[]
  /**
   * Other addresses of this same destination: views of one page that each have
   * a URL (the Overview's tabs) but one row in the rail. The rail remembers them as
   * it remembers `to`, so coming back to it reopens the view that was open.
   */
  views?: readonly NavPath[]
  /**
   * The management surface this destination needs, from the deployment
   * bootstrap (`GET /v1/bootstrap`). The topology axis: does the process
   * serving this page host the surface at all? A missing one is ungated, which
   * is right for the Overview index: it is the deployment's own front page and
   * reads whatever it is allowed to.
   */
  surface?: string
  /**
   * The capability this deployment must be entitled to. The licensing
   * axis, resolved through `shared/hooks/useEntitlements`. A missing one is
   * ungated, which is the ordinary case in this build.
   */
  capability?: string
  /**
   * Operator-only, by how the server refuses it. Neither value shows a row
   * before the answer arrives. On a failed read, `"unlisted"` (the server 404s,
   * as `/admin` does) stays hidden so the rail does not reveal it, and
   * `"refused"` (the server 403s) shows, since its page reports the refusal.
   * Client-side only: the server authorizes every request.
   */
  operatorOnly?: "unlisted" | "refused"
  /**
   * Who in the organization may open this destination, for one that is not
   * everyone's: `"manager"` for an owner or admin of the organization, and
   * `"contributor"` for someone who may run things in the selected
   * workspace, which a viewer may not.
   *
   * A destination in the organization group declares nothing unless it asks
   * something else: that whole rail is a manager's. A page someone may not
   * open is in none of their navigation, and typing its address goes Home
   * (`useRouteAccess`).
   */
  requires?: "manager" | "contributor"
  /**
   * That this destination is of use to a signed-in caller who belongs to no
   * organization: someone who declined their only invitation, or signed in
   * before accepting one.
   *
   * Opt-in, because such a caller has no tenant and no workspace, so nearly
   * every page would open on a refusal. A missing one hides the row from them,
   * which is also what an overlay's row gets unless it says otherwise. Answered
   * by the same context read as `operatorOnly`, whose 404 is what says there is
   * no organization.
   */
  reachableWithoutOrganization?: boolean
}

/** One sidebar link with its deployment and entitlement gating. */
export type NavItem = NavItemBase & {
  /**
   * Destinations nested under this one, rendered as a collapsible group.
   *
   * A child declares no gating of its own and inherits the parent's: the
   * group exists because the pages belong together, and a deployment that
   * hosts the surface hosts all of them.
   */
  children?: readonly NavChild[]
}

/** A destination nested under another, gated with its parent by default. */
export interface NavChild {
  to: NavPath
  label: string
  /**
   * The child's own glyph, as `otari-ai/frontend`'s nested leaves carry one.
   * The rail does not draw it on an expanded row, where the indent marks the
   * nesting, but the collapsed flyout does: there the rows hang off an icon in
   * a menu rather than under a parent, and have no indent to read.
   */
  icon: IconType
  /** As on `NavItem`. */
  holds?: readonly string[]
  /**
   * The surface this destination needs, when it is not the parent's.
   *
   * Grouping is an editorial choice and gating is a fact about the deployment,
   * so the two can disagree: a group can hold a page another surface serves.
   * Omitted, the child inherits the parent's, which is the ordinary case.
   */
  surface?: string
}

/**
 * A group of links under a shared heading.
 *
 * A section with no `label` renders as a divider instead of a heading, which is
 * what sets the index and the system group off from the labeled ones. A section
 * whose items are all gated away renders nothing at all, heading included.
 */
export interface NavSection {
  id: string
  label?: string
  items: readonly NavItem[]
}

/**
 * Items an overlay adds to a section the base registry declares.
 *
 * The seam `overlaySections.ts` cannot cover: that one appends whole sections,
 * and an overlay's destination does not always want one of its own. Billing
 * belongs in "Cost & billing" beside `/budgets`, a
 * section the base owns, so without this an overlay would have to edit
 * `registry.ts` to place it, which cardinal rule 6 rules out.
 *
 * A contribution is appended to its section, after every row the base declares
 * there, as `composeNavSections` appends a whole section after the base ones.
 * The overlay orders its own items; it does not interleave them with the base's.
 * A contribution naming a section this registry does not declare is dropped,
 * the same way a stale `NavLabelOverride` is: a section renamed out from under
 * an overlay costs it the rows it contributed, not the sidebar.
 */
export interface NavItemContribution {
  /** Id of the base `NavSection` these items are appended to. */
  sectionId: string
  items: readonly NavItem[]
}

/**
 * A rename of one base section's labels: its heading, and the labels of the
 * disclosures inside it.
 *
 * How an overlay relabels an entry the base declares, rather than contributing
 * one of its own. Labels only: a different destination, icon, or gate is a
 * section of the overlay's own through `overlaySections.ts`.
 *
 * Same name as `otari-ai/frontend/src/app/nav/types.ts`'s `NavLabelOverride`,
 * with its two fields pointing at this registry's label sites. Both differ in
 * name for the reason the shapes differ: a section's heading is `label` here and
 * `header` there, and nesting is `children` here where there it is a single
 * `NavDisclosure`, so a section here can hold several disclosures and a rename
 * has to say which.
 */
export interface NavLabelOverride {
  /** Id of the base `NavSection` this override targets. */
  sectionId: string
  /** Replaces the section's heading when set. */
  label?: string
  /**
   * Replaces the label of the nested group at this path, when set.
   *
   * Keyed by the group's own `to`, the same field the registry declares it
   * under, so an override that names a path no longer nested under this section
   * is dropped rather than applied to the wrong row.
   */
  disclosureLabels?: Readonly<Partial<Record<NavPath, string>>>
}

/**
 * What a page asks of the caller. `operator` and `manager` are the
 * deployment's and the organization's; `workspace-manager` is an owner or
 * admin of the workspace the address names, or of the organization;
 * `contributor` is someone who may run things in the selected workspace.
 */
export type Requirement =
  | "operator"
  | "manager"
  | "workspace-manager"
  | "contributor"

declare module "@tanstack/react-router" {
  interface StaticDataRouteOption {
    /**
     * Who may open a route the registry does not govern, read before the
     * registry entry its address falls under. For a build's own route below a
     * gated one, such as a redirect under `/settings` that opens to everyone
     * (`anyone`) while `/settings` is the operator's.
     */
    access?: Requirement | "anyone"
  }
}
