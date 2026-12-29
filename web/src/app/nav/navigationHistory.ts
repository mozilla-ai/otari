/**
 * Where you were, so the Settings row and the "Back to {workspace}" band return
 * you there rather than resetting you.
 *
 * A stored value is written and read back only for a registered destination the
 * caller can still open: a gated-off route stays registered and reachable by
 * URL, and resuming onto it would land on the "not available here" panel.
 *
 * It lives here rather than in `shared/helpers` (where `otari-ai` keeps its
 * counterpart) because deciding which rail a path belongs to is
 * `navContextForPath`'s job, and `src/shared` may not import `src/app`.
 */

import {
  isPathVisible,
  NAV_ITEMS,
  type NavContext,
  navContextForPath,
} from "./registry"
import type { NavItem, NavPath } from "./types"

const STORAGE_KEYS: Record<NavContext, string> = {
  workspace: "otari.dashboard.lastWorkspaceLocation",
  organization: "otari.dashboard.lastOrganizationLocation",
  deployment: "otari.dashboard.lastDeploymentLocation",
}

/** The last settings page, whichever group of the settings rail holds it. */
const SETTINGS_KEY = "otari.dashboard.lastSettingsLocation"

const WORKSPACE_PAGE =
  /^\/workspaces\/([^/?]+)\?tab=(general|providers|memory)$/

/** A workspace's page as the settings rail links it. */
export interface WorkspaceTarget {
  workspaceId: string
  tab: "general" | "providers" | "memory"
}

export type SettingsTarget =
  | { to: NavPath }
  | {
      to: "/workspaces/$workspaceId"
      params: { workspaceId: string }
      search: { tab: WorkspaceTarget["tab"] }
    }

/**
 * A place to return to.
 *
 * The destination only, not its filters. The design asks for the page you were
 * last on, and this dashboard keeps every filter in the URL: restoring those too
 * would drop you back into a twelve-month usage window or a model filter you set
 * days ago, which reads as the app having lost your place rather than kept it.
 */
export interface RememberedLocation {
  to: NavPath
}

/**
 * The registered destination at this pathname, if it is one.
 *
 * Exact matches only, leaves and nested children alike. A deeper path
 * (`/organization/members/abc`) resolves to no destination and is therefore not
 * remembered, which is the right trade: the design asks for the page you were
 * on, and a detail view's id may not exist by the time you come back.
 *
 * Note the asymmetry with the visibility question below, which is deliberate:
 * *what counts as a destination* is stricter here than in the registry's own
 * prefix matching, while *whether a destination is served* is the registry's
 * answer verbatim, because that is the answer the shell will act on when the
 * link is followed.
 */
function destinationAt(pathname: string): NavPath | undefined {
  return NAV_ITEMS.flatMap((item) => [
    item.to,
    ...(item.views ?? []),
    ...(item.children ?? []).map((child) => child.to),
  ]).find((to) => to === pathname)
}

function store(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value)
  } catch {
    // Storage can be disabled. Losing the memory costs a landing page only.
  }
}

function read(key: string): string | undefined {
  try {
    return window.localStorage.getItem(key) ?? undefined
  } catch {
    return undefined
  }
}

/**
 * Record the current location. A no-op for anything that is not a destination
 * the caller can open. `workspacePage` is the selected workspace's own page
 * when that is what is on screen; another workspace's page is not recorded.
 */
export function rememberLocation(
  pathname: string,
  isVisible: (item: NavItem) => boolean,
  workspacePage?: WorkspaceTarget,
): void {
  if (workspacePage) {
    const { workspaceId, tab } = workspacePage
    store(SETTINGS_KEY, `/workspaces/${workspaceId}?tab=${tab}`)
    return
  }
  if (pathname === "/account") {
    store(SETTINGS_KEY, pathname)
    return
  }
  const to = destinationAt(pathname)
  if (!to || !isPathVisible(to, isVisible)) return
  const context = navContextForPath(pathname)
  store(STORAGE_KEYS[context], to)
  if (context !== "workspace") store(SETTINGS_KEY, to)
}

function workspaceTarget({
  workspaceId,
  tab,
}: WorkspaceTarget): SettingsTarget {
  return {
    to: "/workspaces/$workspaceId",
    params: { workspaceId },
    search: { tab },
  }
}

/**
 * The settings page on screen, if it is one. The Settings row reads this ahead
 * of storage, which is written only after the render that would read it.
 */
export function currentSettingsLocation(
  pathname: string,
  isVisible: (item: NavItem) => boolean,
  workspacePage?: WorkspaceTarget,
): SettingsTarget | undefined {
  if (workspacePage) return workspaceTarget(workspacePage)
  if (pathname === "/account") return { to: pathname }
  const to = destinationAt(pathname)
  if (!to || navContextForPath(to) === "workspace") return undefined
  return isPathVisible(to, isVisible) ? { to } : undefined
}

/** `raw` as a destination on `context`'s rail that the caller can still open. */
function openDestination(
  raw: string | undefined,
  context: NavContext,
  isVisible: (item: NavItem) => boolean,
): NavPath | undefined {
  const known = raw ? destinationAt(raw) : undefined
  if (!known || navContextForPath(known) !== context) return undefined
  return isPathVisible(known, isVisible) ? known : undefined
}

/** Where you last were on this rail, if it is still somewhere you can go. */
export function lastLocation(
  context: NavContext,
  isVisible: (item: NavItem) => boolean,
): RememberedLocation | undefined {
  const to = openDestination(read(STORAGE_KEYS[context]), context, isVisible)
  return to ? { to } : undefined
}

/**
 * Where the Settings row goes: the last settings page, else Account.
 * `workspaceId` is the selected workspace's id when the caller may manage it,
 * so a remembered page of any other workspace falls back to Account.
 */
export function lastSettingsLocation(
  isVisible: (item: NavItem) => boolean,
  workspaceId: string | undefined,
): SettingsTarget {
  const account: SettingsTarget = { to: "/account" }
  const raw = read(SETTINGS_KEY)
  // A browser from before this key existed still holds the per-rail ones.
  if (raw === undefined) {
    return (
      lastLocation("organization", isVisible) ??
      lastLocation("deployment", isVisible) ??
      account
    )
  }
  if (raw === account.to) return account
  const workspacePage = WORKSPACE_PAGE.exec(raw)
  if (workspacePage) {
    if (workspaceId === undefined || workspacePage[1] !== workspaceId) {
      return account
    }
    const tab = workspacePage[2] as WorkspaceTarget["tab"]
    return workspaceTarget({ workspaceId, tab })
  }
  const to =
    openDestination(raw, "organization", isVisible) ??
    openDestination(raw, "deployment", isVisible)
  return to ? { to } : account
}
