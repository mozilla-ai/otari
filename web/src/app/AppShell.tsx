import { Button, cn, Disclosure, Popover } from "@heroui/react"
import {
  Link,
  Navigate,
  Outlet,
  useLocation,
  useNavigate,
} from "@tanstack/react-router"
import type { MouseEvent as ReactMouseEvent } from "react"
import { useCallback, useEffect, useRef, useState } from "react"
import type { IconType } from "react-icons"
import {
  FiArrowLeft,
  FiChevronDown,
  FiMenu,
  FiSidebar,
  FiX,
} from "react-icons/fi"
import { AutoUpdate } from "@/app/AutoUpdate"
import { ConnectionStatus } from "@/app/ConnectionStatus"
import { AccountMenu } from "@/app/nav/AccountMenu"
import { CreateKeyRailButton } from "@/app/nav/CreateKeyRailButton"
import {
  lastLocation,
  lastRailContext,
  rememberLocation,
} from "@/app/nav/navigationHistory"
// Seams by their `@/…` specifiers, never relatively: those are the alias keys.
import { MobileWalletNavSlot } from "@/app/nav/overlayMobileWalletSlot"
import { SidebarFooterSlot } from "@/app/nav/overlaySidebarFooterSlot"
import {
  DEPLOYMENT_NAV_SECTIONS,
  DRAWER_NAV_SECTIONS,
  isPathVisible,
  NAV_SECTIONS,
  type NavContext,
  navContextForPath,
  navItemForPath,
  navLabelForPath,
  ORG_NAV_SECTIONS,
  pageLabelForPath,
  railPathForPath,
  visibleNavSections,
} from "@/app/nav/registry"
import {
  NAV_ICON_CLASS,
  NAV_SECTION_HEADING_CLASS,
  navIndicatorClass,
  navRowClass,
} from "@/app/nav/rowStyles"
import { TeamBudget } from "@/app/nav/TeamBudget"
import { TopBarActions } from "@/app/nav/TopBarActions"
import type { NavItem, NavPath, NavSection } from "@/app/nav/types"
import {
  routeAccess,
  useCaller,
  useHeldNavRow,
  useNavVisibility,
  useRouteAccess,
  useRouteVisibility,
  useSurfaceVisibility,
} from "@/app/nav/useNavVisibility"
import { WorkspaceSwitcher } from "@/app/nav/WorkspaceSwitcher"
import { EntitlementResolver } from "@/app/overlayEntitlementResolver"
import { PostSignInGate } from "@/app/overlayPostSignInGate"
import { ShellBanner } from "@/app/overlayShellBanner"
import { PendingPage } from "@/app/PendingPage"
import { TelemetryIdentity } from "@/app/TelemetryIdentity"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { useAdoptBrowserAvatar } from "@/features/account/avatar/avatarChoice"
import { FeedbackDialog } from "@/features/feedback/FeedbackDialog"
import { CreateKeyHost } from "@/features/keys/CreateKeyHost"
import { useOpenCreateKey } from "@/features/keys/openCreateKey"
import { PricingWarning } from "@/features/models/PricingWarning"
import { UnpricedUsageWarning } from "@/features/models/UnpricedUsageWarning"
import { useCanCreateKey } from "@/features/organization/access"
import { StarPrompt } from "@/features/starPrompt/StarPrompt"
import { UpdateCheckPrompt } from "@/features/updateCheck/UpdateCheckPrompt"
import { UpdateNotice } from "@/features/updateCheck/UpdateNotice"
import { useSessionCaller } from "@/shared/api/auth"
import { useOrganizationContext } from "@/shared/api/organizations"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment } from "@/shared/hooks/useDeployment"
import { useDocumentTitle } from "@/shared/hooks/useDocumentTitle"
import { useEntitlements } from "@/shared/hooks/useEntitlements"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"

// One width, not a range: 240px, or 72px collapsed. Collapse is the only size
// control either rail needs: the rows inside are a fixed layout, so a width
// between those two values buys a longer truncation point and nothing else,
// while a drag handle on the page's main seam is a thing to catch by accident.
const SIDEBAR_WIDTH = "w-[15rem]"
const COLLAPSED_SIDEBAR_WIDTH = "w-[4.5rem]"
const SIDEBAR_COLLAPSED_KEY = "otari.dashboard.sidebarCollapsed"

// Below this width the sidebar's fixed footprint squashes page content, so it
// switches to an off-canvas drawer toggled from the header. Matches Tailwind's
// `md` breakpoint (the classes that hide the trigger and drawer chrome use `md:`).
const MOBILE_QUERY = "(max-width: 767px)"

function readIsMobile(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function")
    return false
  return window.matchMedia(MOBILE_QUERY).matches
}

function readStoredCollapsed(): boolean {
  if (typeof window === "undefined") return false
  try {
    return window.localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1"
  } catch {
    return false
  }
}

/**
 * Destinations reported under a name other than their last path segment. The
 * Traces row is still counted as "sessions", the name reports filtered on
 * `TAB_CHANGED` already use.
 */
const TAB_NAME_OVERRIDES: Partial<Record<NavPath, string>> = {
  "/traces": "sessions",
}

/**
 * What a destination is called in `TAB_CHANGED`.
 *
 * The last segment of the path, which is the derivation
 * `otari-ai/frontend/src/app/SidebarItems.tsx` already uses, so a page that
 * exists in both rails is reported under one name. The index has no segment to
 * take and is named rather than reported as an empty string.
 */
function tabNameForPath(to: NavPath): string {
  return (
    TAB_NAME_OVERRIDES[to] ?? to.split("/").filter(Boolean).pop() ?? "index"
  )
}

/**
 * The rails the drawer can open as a level inside itself, which is not every
 * context: the workspace rail is the one the drawer starts on, so it is
 * something you come back to rather than open into.
 *
 * Narrowed rather than reusing `NavContext`, so a fourth context that does want
 * a level is a compile error at the call site instead of a silent fall-through.
 */
type MobileLevel = Exclude<NavContext, "workspace">

/**
 * Which sections each rail draws. A record rather than a ternary, so adding a
 * context is a line here instead of an edit at every site that asks which rail
 * is showing.
 */
const RAIL_SECTIONS: Record<NavContext, readonly NavSection[]> = {
  workspace: NAV_SECTIONS,
  organization: ORG_NAV_SECTIONS,
  deployment: DEPLOYMENT_NAV_SECTIONS,
}

/**
 * Which rail a `TAB_CHANGED` belongs to.
 *
 * These values are ours, not the platform's, which this comment used to claim
 * the other way round. `otari-ai` fires `TAB_CHANGED` from `SidebarItems.tsx`
 * with whatever `trackContext` its sections carry, and that field is an
 * unconstrained `string?` that its own registry never sets; searching the org
 * finds `"workspace_sidebar"` and `"organization_settings"` in this file and its
 * test and nowhere else. So nothing outside this repo defines or validates them.
 *
 * That makes the vocabulary ours to extend and the cost of extending it ours
 * too: the consumer is Mixpanel, which accepts any property value, so a new
 * string is never dropped, and the only consequence is that a page moving to a
 * new context ends one funnel line and starts another.
 *
 * A record rather than a ternary, for the reason the sections above are one: a
 * two-way answer over a three-way space does not fail when a third arrives, it
 * falls through and reports the wrong rail. This was a ternary when the
 * deployment context landed, and every visit to Settings or Accounts was filed
 * under the workspace sidebar until someone read it.
 *
 * `deployment_settings` is new, and recording these pages under it rather than
 * keeping `organization_settings` is a deliberate break: the old line stops and
 * a new one starts, rather than a moved page quietly extending a funnel it is no
 * longer part of.
 */
const TRACK_CONTEXTS: Record<NavContext, string> = {
  workspace: "workspace_sidebar",
  organization: "organization_settings",
  deployment: "deployment_settings",
}

function navTrackContext(to: NavPath): string {
  return TRACK_CONTEXTS[navContextForPath(to)]
}

/**
 * Records a move between sidebar destinations.
 *
 * A hook rather than a call inside `NavRowLink`, because the rows inside a rail
 * are not the only way to move within the sidebar: the account menu's row that
 * crosses into the organization rail navigates to a registry destination
 * without going through `NavRowLink`, and would go unrecorded if only the rows
 * were.
 */
function useRecordNavigation(): (to: NavPath, isActive: boolean) => void {
  const { recordEvent } = useTelemetry()

  return (to, isActive) => {
    // Only a move: clicking the row you are already on is not a navigation, and
    // counting it would inflate whichever page people sit on longest.
    if (isActive) {
      return
    }
    // The context is read from the destination rather than from the rail that
    // was showing, so a row that crosses between the two is recorded where it
    // landed.
    recordEvent(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: tabNameForPath(to),
      context: navTrackContext(to),
    })
  }
}

/**
 * One row of the rail, pointing at one destination.
 *
 * Shared by the leaves, a group's children, and a group that has collapsed to a
 * single child, so the three cannot drift: they are the same row with a
 * different indent and a different label.
 *
 * Collapsed, the label survives as the accessible name and as the tooltip,
 * because the visible text is what a sighted reader loses and the only thing an
 * assistive one had.
 */
function NavRowLink({
  to,
  label,
  icon: Icon,
  isActive,
  isCollapsed,
  isNested,
  onNavigate,
}: {
  to: NavPath
  label: string
  icon?: IconType
  isActive: boolean
  isCollapsed?: boolean
  isNested?: boolean
  onNavigate: () => void
}) {
  const recordNavigation = useRecordNavigation()

  return (
    <Link
      to={to}
      // Exact, because the default is a prefix match: on /organization/members
      // that leaves `aria-current` on "Org settings" as well as on the child.
      activeOptions={{ exact: true }}
      onClick={() => {
        recordNavigation(to, isActive)
        onNavigate()
      }}
      className={`${navRowClass({ isActive, isCollapsed, isNested })} w-full`}
      // The row drawn selected is the one announced as current. The link's own
      // match is exact on the path and its search, so on a detail page or an
      // address with a query string it said nothing.
      aria-current={isActive ? "page" : undefined}
      aria-label={isCollapsed ? label : undefined}
      title={isCollapsed ? label : undefined}
    >
      {/* A nested row draws no glyph: the indent is what marks it as one, and
          repeating the parent's lane would undo that. The flyout a collapsed
          group opens is the exception, and it is not nested: those rows hang in
          a menu with no indent to read. */}
      {Icon && !isNested ? (
        <Icon className={NAV_ICON_CLASS} aria-hidden="true" />
      ) : null}
      {isCollapsed ? null : (
        <span className="min-w-0 flex-1 truncate">{label}</span>
      )}
    </Link>
  )
}

/**
 * A sidebar entry with destinations nested under it, drawn the way the design
 * draws Routing and Tools: a row that expands rather than navigates, and
 * indented children below it.
 *
 * Open when the current route is one of its children, so arriving by URL shows
 * where you are rather than a collapsed group. Held in state after that, so
 * closing it stays closed while you read the page it opened.
 *
 * Three shapes, and which one it takes is decided by how many children survive
 * gating and whether the rail is collapsed:
 *
 * **One child** and it is not a group at all, but that child wearing the
 * parent's name and glyph. A disclosure that opens onto a single row asks for a
 * click to tell you nothing, and this is reachable: a deployment without the
 * tools surface leaves Routing holding only Policies.
 *
 * **Collapsed** and it is an icon that opens a flyout of the children. This is
 * the case the rail used to lose: the parent linked straight to its own page, so
 * Guardrails, Web search and Code execution had no collapsed affordance at all
 * and a bookmark was the only way back to them.
 */
function NavGroup({
  item,
  currentPath,
  onNavigate,
  isVisible,
  isCollapsed,
}: {
  item: NavItem
  currentPath: string
  onNavigate: () => void
  isVisible: (item: NavItem) => boolean
  isCollapsed: boolean
}) {
  // A child is gated on the entry `navItemForPath` answers for it, which
  // carries its own surface and capability, so the row and the route cannot
  // disagree: a child served by another surface than its group's would
  // otherwise keep its link and land on the "not available here" panel.
  const children = (item.children ?? []).filter((child) =>
    isVisible(navItemForPath(child.to) ?? item),
  )
  const holdsCurrent = children.some((child) => child.to === currentPath)
  const [open, setOpen] = useState(holdsCurrent)
  const [flyoutOpen, setFlyoutOpen] = useState(false)
  // Follows the route when navigation lands inside the group from elsewhere
  // (a link on a page, a bookmark), without fighting a manual close.
  const [lastHeld, setLastHeld] = useState(holdsCurrent)
  if (holdsCurrent !== lastHeld) {
    setLastHeld(holdsCurrent)
    if (holdsCurrent) setOpen(true)
  }

  const only = children.length === 1 ? children[0] : undefined
  if (only) {
    return (
      <NavRowLink
        to={only.to}
        label={item.label}
        icon={item.icon}
        isActive={currentPath === only.to}
        isCollapsed={isCollapsed}
        onNavigate={onNavigate}
      />
    )
  }

  if (isCollapsed) {
    return (
      <Popover isOpen={flyoutOpen} onOpenChange={setFlyoutOpen}>
        {/* HeroUI's Button, not a plain one: the popover wires its trigger
            through react-aria, and a bare <button> leaves it unopenable. */}
        <Button
          variant="ghost"
          aria-label={item.label}
          className={`${navRowClass({ isActive: holdsCurrent, isCollapsed: true })} w-full`}
        >
          <item.icon className={NAV_ICON_CLASS} aria-hidden="true" />
        </Button>
        <Popover.Content placement="right top">
          <Popover.Dialog
            aria-label={item.label}
            className="flex w-56 flex-col gap-0.5"
          >
            {/* Named, because the icon that opened this is the only other thing
                saying which group these belong to, and it is off to the side. */}
            <p className="flex min-h-8 items-center px-3 text-overline">
              {item.label}
            </p>
            {children.map((child) => (
              <NavRowLink
                key={child.to}
                to={child.to}
                label={child.label}
                icon={child.icon}
                isActive={currentPath === child.to}
                onNavigate={() => {
                  setFlyoutOpen(false)
                  onNavigate()
                }}
              />
            ))}
          </Popover.Dialog>
        </Popover.Content>
      </Popover>
    )
  }

  return (
    // HeroUI's own disclosure, which is what `otari-ai/frontend`'s
    // `NavigationBranch` opens its branches with, so the two rails expand the
    // same way. React Aria measures the panel and writes
    // `--disclosure-panel-height` onto it, which is the variable HeroUI's
    // `.disclosure__content` transitions (200ms height on `--ease-out-quad`,
    // 200ms opacity on `--ease-out`), so the rows slide open *and* shut rather
    // than appearing and vanishing.
    //
    // The gap belongs to the expanded state only: the panel stays mounted at
    // zero height while shut, so an unconditional gap would leave a stray 2px
    // hanging under every closed group.
    <Disclosure
      isExpanded={open}
      onExpandedChange={setOpen}
      className={cn("flex flex-col", open && "gap-0.5")}
    >
      {/* A plain wrapper rather than `Disclosure.Heading`: HeroUI renders that
          as an <h3>, which put every group's label ("Routing", "Tools") into the
          document outline of every page, so a screen-reader user navigating by
          heading landed on nav chrome between a page's own sections. The toggle
          is the `Disclosure.Trigger` button below, which carries its own
          `aria-expanded` and needs no heading role to work. */}
      <div>
        {/* `ancestor`, not `isActive`: the selected row is the child below,
              which is visible whenever this trigger is expanded. The collapsed
              rail's trigger a few lines up keeps the full selected marker,
              because there no child is on screen to carry it. */}
        <Disclosure.Trigger
          className={`${navRowClass({ isAncestor: holdsCurrent })} w-full`}
        >
          <item.icon className={NAV_ICON_CLASS} aria-hidden="true" />
          <span className="min-w-0 flex-1 truncate text-left">
            {item.label}
          </span>
          <FiChevronDown
            aria-hidden="true"
            className={navIndicatorClass({ open })}
          />
        </Disclosure.Trigger>
      </div>
      {/* The rows sit straight in the panel rather than in a `Disclosure.Body`,
          which wraps its children in a div carrying 0.5rem of padding that no
          className can reach: it would inset these rows from the lane their
          siblings share and clip their fill short at both edges. */}
      {/* `focus-within:overflow-visible` because HeroUI's `.disclosure__content`
          is `overflow: clip` (that is what keeps the rows out of sight while the
          panel animates), and a nested row is exactly the panel's width, so the
          2px its focus ring paints outside its border box was being cut off on
          every edge. The clip is only needed while the panel is moving, and it
          cannot be moving while something inside it holds focus: closing the
          group puts focus on the trigger, which is outside the panel. */}
      {/* The spine is drawn *inside* the panel rather than as a border on it,
          because a `border-l` here would narrow every child by a pixel and inset
          its fill from the rail's edge, which `rowStyles.ts` explains is
          deliberately not how a nested row is indented. Absolutely positioned at
          20px, the center of the parent's icon lane, so the rule reads as
          descending from the group's own mark. */}
      <Disclosure.Content className="relative flex flex-col before:absolute before:top-0 before:bottom-0 before:left-5 before:w-px before:bg-border before:content-[''] focus-within:overflow-visible">
        {children.map((child) => (
          <NavRowLink
            key={child.to}
            to={child.to}
            label={child.label}
            icon={child.icon}
            isActive={currentPath === child.to}
            isNested
            onNavigate={onNavigate}
          />
        ))}
      </Disclosure.Content>
    </Disclosure>
  )
}

/**
 * The shell, with the entitlement axis resolved above it and a post-sign-in step
 * able to sit in front of it.
 *
 * Two components rather than one because a provider is invisible to the
 * component that renders it: `AppShellChrome` reads the axis through
 * `useNavVisibility`, so a resolver mounted inside its body would answer every
 * consumer below it and none of the ones that decide the rail. Mounted here it
 * sits above both halves the axis gates, the navigation and the `<Outlet>` the
 * routes render into, which is what the seam is for. The base default renders
 * its children unchanged, so this build's shell is the shell it was.
 *
 * Here rather than in `__root.tsx` or beside `DeploymentProvider` in `App.tsx`,
 * because everything that reads the axis is inside the shell and because the
 * resolver a superset build swaps in issues a query: it belongs behind the auth
 * gate `App.tsx` puts the router behind, not in front of it. So the surfaces
 * that render instead of the shell (the sign-in screen, the public auth pages)
 * are deliberately outside it: none of them gates on a
 * capability, and a visitor without a session has nothing to resolve one from.
 *
 * `PostSignInGate` is the seam for anything that has to be shown once, in front
 * of the whole app, after a session exists (otari#789): otari.ai's signup
 * profile questions, in the build that has a signup. It is mounted here rather
 * than anywhere else because its position *is* its contract, all three
 * boundaries of it, and the module docstring is where that lives.
 */
export function AppShell() {
  return (
    <EntitlementResolver>
      <PostSignInGate>
        {/* The Create API key dialog, opened from any page that offers a key. */}
        <CreateKeyHost>
          <AppShellChrome />
        </CreateKeyHost>
      </PostSignInGate>
    </EntitlementResolver>
  )
}

function AppShellChrome() {
  const { feedback_enabled } = useDeployment()
  const [feedbackOpen, setFeedbackOpen] = useState(false)
  // The rail's Create API key, which opens the dialog `CreateKeyHost` holds.
  const canCreateKey = useCanCreateKey()
  const openCreateKey = useOpenCreateKey()
  const feedbackTriggerRef = useRef<HTMLButtonElement>(null)

  // Navigation is data: the shell renders whatever the registry declares and
  // decides visibility from the deployment and the entitlements,
  // rather than each page asking what it is running against.
  const isVisible = useNavVisibility()
  const isHeld = useHeldNavRow()
  const recordNavigation = useRecordNavigation()
  const { pathname } = useLocation()
  const navigate = useNavigate()
  useDocumentTitle(pageLabelForPath(pathname))
  // Every signed-in page, so an avatar picked before picks were stored reaches
  // the profile on the first load, whichever page that is.
  useAdoptBrowserAvatar()
  // A gated-off destination is still reachable by bookmark or shared URL, so the
  // shell answers those with a panel instead of a page whose every request the
  // server would refuse. An unregistered path (the guide, the 404 splat) has no
  // entry and is never gated.
  const currentItem = navItemForPath(pathname)
  // A page the caller may not open answers as an unknown address does, by
  // going Home. Decided once their role is known: until then the page waits,
  // so nobody who may open it is sent away while it loads.
  const access = useRouteAccess()(pathname)
  const routeCaller = useCaller()
  // Through the registry's predicate rather than `isVisible(currentItem)` here,
  // so this and the rail memory cannot answer "is this destination served"
  // differently: whichever way the nested case resolves, both read it from one
  // place.
  //
  // The route predicate, not the rail one: they part on the caller axis alone,
  // and both reasons are in `useRouteVisibility`. Short version: that axis is a
  // query, so gating the route on it would show the panel below to a real
  // operator until it answered, and a caller who is not one is owed the page's
  // own words rather than a claim that the deployment does not serve it.
  const isRouteVisible = useRouteVisibility()
  const routeIsGatedOff = !isPathVisible(pathname, isRouteVisible)
  // Kept beside that answer rather than folded into it, because the two are
  // different claims: "gated off" decides whether the page renders, and this
  // decides whether the shell may yet say *why*. The panel below asserts that
  // this deployment does not serve the page, which is not something the shell
  // knows while the entitlement axis is still resolving. Always settled in this
  // build, where `useEntitlements` answers from a constant, so this is a branch
  // a superset build's asynchronous resolver takes and the base never does.
  // `EntitlementGate` has had a `loading` state for precisely this reason since it
  // was written; the rail needs none, because a row that appears late is not a
  // row that told anyone it was missing.
  const { isLoading: entitlementsResolving } = useEntitlements()
  // Narrowed to the entitlement axis, because only that one can still be
  // resolving. A route gated off because this deployment does not host the
  // surface was answered by the bootstrap before the page rendered, so waiting
  // on the entitlement query would hold back a panel that is already correct and
  // that the query cannot change. Asking the surface half separately is what
  // distinguishes the two, since `isPathVisible` composes them and reports only
  // that something hid the route.
  const hostsRouteSurface = useSurfaceVisibility()
  const answerIsStillComing =
    routeIsGatedOff &&
    entitlementsResolving &&
    isPathVisible(pathname, hostsRouteSurface)
  // Which of the two sidebars this path belongs under. The organization context
  // is a separate rail reached from the account menu, not a section inside the
  // workspace one, so the two never render together.
  // Not the rail of a page about to send its visitor Home.
  const navContext =
    access === "blocked" ? "workspace" : navContextForPath(pathname)
  const inOrganization = navContext === "organization"
  const inDeployment = navContext === "deployment"
  const organization = useOrganizationContext()
  // The identity the gateway reads the shared email from, so the address the
  // dialog offers is the one that is sent.
  const caller = useSessionCaller()
  const { selected: selectedWorkspace } = useSelectedWorkspace()
  // True for the local operator, who owns the organization the gateway
  // provisioned for itself, and load-bearing for every account that signs in
  // without managing it (otari-ai#1716). The same answer that decides whether
  // the organization's pages open, so it fails open as they do when the
  // context read fails: hiding the way there because one query failed strands
  // every destination behind it, and the server authorizes each request anyway.
  const managesOrganization =
    routeAccess({ route: "/organization", params: {} }, routeCaller) === "open"

  // Both rails remember where you were, so the controls that cross between them
  // return you rather than resetting you. Recorded here rather than on those
  // controls' clicks, so leaving a rail by a link on a page or by a bookmark
  // updates the memory too.
  // Both halves take the visibility predicate: a gated-off destination is
  // registered and reachable by URL, so without it the memory would both record
  // the visit that landed on "not available here" and resume onto it.
  useEffect(() => {
    rememberLocation(pathname, isVisible)
  }, [pathname, isVisible])
  const organizationLanding = lastLocation("organization", isVisible)
  const organizationTo = organizationLanding?.to ?? "/organization/members"
  const workspaceLanding = lastLocation("workspace", isVisible)
  const deploymentLanding = lastLocation("deployment", isVisible)
  // Which rail the deployment one returns to. It is reached from a control that
  // renders on both of the others, so "back" has no static answer and this is
  // the only thing that remembers which one you were on.
  const returnContext = lastRailContext(isVisible)
  // Named once: the same string is the row's visible text, its accessible name
  // when collapsed, and its tooltip, and three copies of it is three chances for
  // the name a screen reader hears to drift from the one on screen.
  // Both fallbacks are load-bearing: either name can be absent while its query
  // is in flight, and "Back to undefined" for a frame is worse than a generic
  // word. The deployment rail's label follows `returnContext`, so it must take
  // the same fallback the link does or the two describe different places.
  const returnsToOrganization = inDeployment && returnContext === "organization"
  const backLabel = returnsToOrganization
    ? `Back to ${organization.data?.organization?.name ?? "organization"}`
    : `Back to ${selectedWorkspace?.name ?? "workspace"}`
  const backTo = returnsToOrganization
    ? organizationTo
    : (workspaceLanding?.to ?? "/")

  const asideRef = useRef<HTMLElement>(null)
  const mainRef = useRef<HTMLElement>(null)
  const toggleRef = useRef<HTMLButtonElement>(null)
  // Tracks the touch that began a swipe gesture, so the end handler can
  // measure displacement without storing intermediate move coordinates.
  // The identifier ties the end event to the same contact that started it,
  // so a second finger lifting does not trigger the drawer.
  const swipeStartXRef = useRef<number | null>(null)
  const swipeStartYRef = useRef<number | null>(null)
  const swipeTouchIdRef = useRef<number | null>(null)
  const railBackRef = useRef<HTMLButtonElement>(null)
  const accountTriggerRef = useRef<HTMLButtonElement>(null)
  const restoreSidebarFocusRef = useRef(false)
  const returnFocusToToggleRef = useRef(false)
  const [collapsed, setCollapsed] = useState<boolean>(readStoredCollapsed)
  const [isMobile, setIsMobile] = useState<boolean>(readIsMobile)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  // A rail opened as a level *inside* the drawer rather than by going to a page.
  // Mobile only, and only from the workspace rail: the rails are a context
  // switch rather than a section, and navigating would close the drawer over the
  // rail it opened. A level keeps that rail on screen, and choosing a destination
  // in it is what dismisses the drawer. From the organization or deployment rail
  // the page is already in that context, so the Organization row navigates.
  const [mobileRailLevel, setMobileRailLevel] = useState<MobileLevel>()

  // Every control that leaves the drawer goes through this rather than lowering
  // the one flag it knows about, so the submenu cannot outlive the drawer that
  // framed it: reopening the menu from a workspace page would otherwise land
  // back on the organization rows the last tap left showing.
  const closeMobileNav = useCallback(() => {
    setMobileNavOpen(false)
    setMobileRailLevel(undefined)
  }, [])

  // Which of the two rails is drawn. The route decides it, except on mobile,
  // where the drawer can be one level down inside the organization rail while
  // the page behind it is still a workspace page.
  // Which rail is drawn. The route decides it, except on mobile, where the
  // drawer can be a level inside another rail while the page behind it is still
  // the one you were on. Asked as "which", not as a stack of "is it the X rail"
  // booleans: a third context turns every such boolean into a three-way answer
  // that can silently stay two-way, which is how a rail ends up rendering for a
  // page it does not own.
  const railContext: NavContext =
    (isMobile ? mobileRailLevel : undefined) ?? navContext
  const showOrganizationRail = railContext === "organization"
  const showDeploymentRail = railContext === "deployment"
  // Filtered before it is indexed, so the divider and top margin below key off
  // the first *rendered* section rather than the first registered one.
  const visibleSections = visibleNavSections(
    isMobile && railContext === "workspace"
      ? DRAWER_NAV_SECTIONS
      : RAIL_SECTIONS[railContext],
    (item) => isVisible(item) || isHeld(item),
  )

  // Track the mobile breakpoint so the sidebar can render as an off-canvas
  // drawer below it and as the fixed-width rail above it. Closing the drawer when
  // the viewport grows past the breakpoint keeps a stale open state from leaving
  // a fixed overlay stranded over the desktop layout.
  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    )
      return
    const query = window.matchMedia(MOBILE_QUERY)
    const onChange = (event: MediaQueryListEvent) => {
      if (!event.matches) {
        restoreSidebarFocusRef.current =
          asideRef.current?.contains(document.activeElement) ?? false
        closeMobileNav()
      }
      setIsMobile(event.matches)
    }
    // Safari < 14 (and some older engines) only expose the deprecated
    // addListener/removeListener; fall back to it so the shell doesn't throw.
    if (typeof query.addEventListener === "function") {
      query.addEventListener("change", onChange)
      return () => query.removeEventListener("change", onChange)
    }
    query.addListener(onChange)
    return () => query.removeListener(onChange)
  }, [closeMobileNav])

  // Escape closes the drawer, matching the dismissible-overlay convention. The
  // organization submenu first when it is open, so one press unwinds one level
  // rather than taking the whole menu with it when the row you were after is
  // the level above.
  useEffect(() => {
    if (!mobileNavOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      if (mobileRailLevel) setMobileRailLevel(undefined)
      else setMobileNavOpen(false)
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [mobileNavOpen, mobileRailLevel])

  // Focus management for the mobile drawer, which is a modal overlay: move focus
  // into it when it opens and restore focus to the toggle when it closes, so
  // keyboard and screen-reader users are neither stranded inside a hidden panel
  // nor dropped back to the top of the document. A breakpoint change to desktop
  // keeps focus on the sidebar when it came from the drawer, rather than moving
  // it to the now-hidden toggle or losing it when the submenu unmounts.
  useEffect(() => {
    if (!isMobile) {
      if (restoreSidebarFocusRef.current) {
        restoreSidebarFocusRef.current = false
        asideRef.current?.focus()
      }
      return
    }
    if (mobileNavOpen) {
      returnFocusToToggleRef.current = false
      asideRef.current?.focus()
    } else if (
      returnFocusToToggleRef.current ||
      asideRef.current?.contains(document.activeElement)
    ) {
      returnFocusToToggleRef.current = false
      toggleRef.current?.focus()
    }
  }, [isMobile, mobileNavOpen])

  // A level inside the drawer rather than a second overlay, so it moves focus
  // the way the drawer does: onto the control that leaves the level when it
  // opens, and back onto whatever opened it when it closes. Both unmount when
  // the level changes, so without this a tap leaves focus on an element that is
  // gone and drops a keyboard or AT cursor to the top of the document.
  //
  // Both levels are opened from the account menu's popover, which has closed by
  // the time the level is on screen, so focus returns to the account band's
  // trigger: the control that is still there and the one the reader pressed to
  // start with.
  useEffect(() => {
    if (!isMobile || !mobileNavOpen) return
    if (mobileRailLevel) {
      railBackRef.current?.focus()
      return
    }
    // Only when the control that closed the level has left focus behind it. On
    // the render that opens the drawer, focus is on the panel itself, and
    // pulling it down to the account band would skip the whole rail.
    if (document.activeElement === document.body) {
      accountTriggerRef.current?.focus()
    }
  }, [isMobile, mobileNavOpen, mobileRailLevel])

  useEffect(() => {
    try {
      window.localStorage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? "1" : "0")
    } catch {
      // Ignore storage errors; the collapse state still applies for this session.
    }
  }, [collapsed])

  // Move focus (and scroll) to the page's main region, past the header and the
  // whole nav. A plain anchor to `#main-content` would leave a fragment in the
  // address and a history entry under it. Focusing the ref directly keeps the
  // address intact; `main` carries tabIndex={-1} so it can accept programmatic
  // focus without joining the tab order.
  const skipToMain = useCallback(
    (event: ReactMouseEvent<HTMLButtonElement>) => {
      event.preventDefault()
      // Focusing the region also scrolls it into view, so no separate scroll call.
      mainRef.current?.focus()
    },
    [],
  )

  // Collapse is a desktop-only affordance; on mobile the drawer always shows
  // the full-width, labeled nav.
  const effectiveCollapsed = isMobile ? false : collapsed
  // While the mobile drawer is open, the page behind it is inert: that is what
  // keeps an AT virtual cursor and Tab out of controls nobody can see. The top
  // bar is deliberately not included, because the control that closes the drawer
  // is in it.
  const backgroundInert = isMobile && mobileNavOpen ? true : undefined

  return (
    // NOTE: This clips rather than hides. `overflow: hidden` makes a box a
    // scroll container, and a control's real input is positioned against this
    // box, so one past the fold gives it a scroll range that focus scrolls.
    <div className="relative flex h-full flex-col overflow-clip">
      {/* The first tab stop: a keyboard user can jump straight to the page body
          instead of tabbing through the whole nav on every route. Visually hidden
          until focused, then pinned top-left over the header (z above it). Goes
          inert with the drawer (like the header/main it targets) so it is not the
          one live background control an AT cursor reaches ahead of the modal, only
          to no-op against an inert main. */}
      <button
        type="button"
        inert={backgroundInert}
        onClick={skipToMain}
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:border focus:border-accent focus:bg-surface focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-link focus:shadow-elevation-md focus:outline-none"
      >
        Skip to main content
      </button>
      {/* Renders nothing. Mounted here rather than at the root because it names
          the actor a session belongs to, and this shell is what a session gets
          you; the pages in front of one have no actor to name. */}
      <TelemetryIdentity />
      <AutoUpdate />
      {/* One wrapper, because the star prompt waits while any band is up and
          there is no shared signal for that: each band decides alone whether it
          renders, and an overlay build's band is invisible to core. */}
      <div data-slot="shell-bands" className="shrink-0">
        <PricingWarning />
        <ShellBanner />
        <UnpricedUsageWarning />
        <UpdateNotice />
      </div>
      <UpdateCheckPrompt />
      {/* `relative` so the mobile drawer can be offset from *this row* rather
          than from the viewport. The row's top edge is the header's top edge,
          and the pricing alarm above it is a band in flow, so a
          viewport-relative offset would leave the drawer covering the header by
          however tall that band is, taking the only control that closes it with
          it. The connection band is not up here: it is the first thing inside
          `main`, below this row's top edge, so it does not enter into this. */}
      <div
        className="relative flex min-h-0 flex-1"
        // What the rail costs the content beside it, for a `position: fixed`
        // overlay that has to center on that content rather than on the
        // viewport. `main` carries `container-type: inline-size`, which does not
        // make it a containing block for a fixed descendant (measured: a fixed
        // probe inside it lands at x=0 while `main` starts at 264), so the
        // offset has to be published rather than inherited from the box.
        // `globals.css` turns it into `--rail-width`.
        //
        // Three states rather than two, and `drawer` is the reason: below `md`
        // the rail is off-canvas and costs the content nothing, which is neither
        // of the other two. Keying this on `collapsed` alone would let the
        // attribute read "collapsed" while the rail was a drawer, and the only
        // thing making that harmless is that the stylesheet's non-zero values
        // sit inside a `md` media query. That would make the attribute and the
        // media query each other's precondition, with nothing in either file
        // saying so, and it would break the first time somebody lifted those
        // declarations out. Saying which of the three it is keeps each end
        // correct on its own.
        data-rail={isMobile ? "drawer" : collapsed ? "collapsed" : "expanded"}
      >
        <aside
          ref={asideRef}
          id="app-sidebar"
          // Named on mobile, where it is a panel that slides over the page
          // rather than the page's own rail. Not a dialog and not modal: the
          // design fills the viewport below the top bar, so nothing is left
          // behind it to trap focus away from, and the control that dismisses it
          // lives in that bar. While closed it is off-canvas, so inert takes its
          // links out of the tab order and the accessibility tree until opened.
          aria-label={isMobile ? "Navigation" : undefined}
          // Programmatically focusable on both layouts so a breakpoint change
          // can preserve focus on the navigation landmark without adding it to
          // the natural tab order.
          tabIndex={-1}
          inert={isMobile && !mobileNavOpen ? true : undefined}
          className={cn(
            // `otari-rail`: the rail is a named place, the way the toolbar and
            // the tables already are, and a ghost control inside it drops its
            // edge rather than each of them remembering to.
            "otari-rail flex flex-col border-r border-border bg-background focus:outline-none",
            isMobile
              ? cn(
                  // Full width, starting below the top bar: `top-14` pairs with
                  // the header's `min-h-14`, which is exact because everything in
                  // that bar truncates rather than wrapping. Absolute within the
                  // row the header leads, not fixed to the viewport, so a banner
                  // above that row moves the drawer down with the header instead
                  // of leaving it over the top of it: the header holds the only
                  // control that closes this, since the design fills the
                  // viewport below the bar and so has no backdrop to dim, no
                  // shadow to lift it off a page you cannot see, and nothing
                  // behind it to dismiss it by.
                  // 250ms on `--ease-out-fluid` is what HeroUI slides its
                  // own Drawer in on, and this is the same gesture.
                  "absolute inset-x-0 top-14 bottom-0 z-40 w-full transition-transform duration-250 ease-out-fluid motion-reduce:transition-none",
                  mobileNavOpen ? "translate-x-0" : "-translate-x-full",
                )
              : cn(
                  // 150ms, which is what `otari-ai/frontend`'s shell collapses
                  // its own rail in.
                  "relative shrink-0 transition-[width] duration-150 motion-reduce:transition-none",
                  collapsed ? COLLAPSED_SIDEBAR_WIDTH : SIDEBAR_WIDTH,
                ),
          )}
        >
          {/* The scope the rail below belongs to. In the workspace context that
              is the switcher; in the organization context it is the way back
              out, which is how the prototype leaves that rail. */}
          {/* The scope band, and its height and rule are load-bearing rather
              than decorative: 56px with a `border-b` on the section tier means
              it lands on exactly the same y as the top bar's own bottom rule,
              so the two meet at the rail's vertical rule and read as one
              unbroken line across the viewport. `h-14` and not `min-h-14`,
              because a row that can grow is a row that can miss it. */}
          <div className="flex h-14 shrink-0 items-center border-b border-border">
            {showOrganizationRail || showDeploymentRail ? (
              <div className="flex h-full w-full items-center">
                {inOrganization || inDeployment ? (
                  <Link
                    to={backTo}
                    onClick={() => {
                      // Leaving a leaf rail is a sidebar move like any other; it
                      // just does not go through `NavRowLink`.
                      recordNavigation(backTo, pathname === backTo)
                      closeMobileNav()
                    }}
                    className={navRowClass({
                      isCollapsed: effectiveCollapsed,
                      isBand: true,
                    })}
                    aria-label={effectiveCollapsed ? backLabel : undefined}
                    title={effectiveCollapsed ? backLabel : undefined}
                  >
                    <FiArrowLeft
                      aria-hidden="true"
                      className={NAV_ICON_CLASS}
                    />
                    {effectiveCollapsed ? null : (
                      <span className="min-w-0 flex-1 truncate">
                        {backLabel}
                      </span>
                    )}
                  </Link>
                ) : (
                  // The submenu's way back, which closes a level rather than
                  // navigating: the page under the drawer is still the workspace
                  // page you opened the menu from, so there is nothing to go back
                  // *to* yet. Same row and same name as the link above, because it
                  // means the same thing to whoever reads it and differs only in
                  // whether the route has moved yet. `cursor-pointer` because a
                  // bare button resolves to the default arrow, which is the one
                  // thing `navRowClass` leaves to its call sites.
                  <button
                    type="button"
                    ref={railBackRef}
                    onClick={() => setMobileRailLevel(undefined)}
                    className={`${navRowClass({ isBand: true })} cursor-pointer`}
                  >
                    <FiArrowLeft
                      aria-hidden="true"
                      className={NAV_ICON_CLASS}
                    />
                    <span className="min-w-0 flex-1 truncate text-left">
                      {backLabel}
                    </span>
                  </button>
                )}
              </div>
            ) : (
              <WorkspaceSwitcher
                isCollapsed={effectiveCollapsed}
                onNavigate={closeMobileNav}
              />
            )}
          </div>
          {/* No bottom padding: the account band closes the rail, so it sits on
              the viewport's edge the way the scope band sits on the top. */}
          <div className="flex min-h-0 flex-1 flex-col gap-3 px-3 pt-3">
            {/* The rail's one action. A key is how every session starts, so it
                leads the workspace rail; a viewer, who is refused one, is not
                offered it. */}
            {railContext === "workspace" && canCreateKey ? (
              <CreateKeyRailButton
                isCollapsed={effectiveCollapsed}
                onPress={() => {
                  closeMobileNav()
                  // Below `md` this closes the drawer it sits in, so the
                  // dialog gives focus back to the drawer's toggle.
                  openCreateKey("sidebar", isMobile ? toggleRef.current : null)
                }}
              />
            ) : null}
            <nav
              // Named so a screen-reader user can tell the rail from any other
              // navigation landmark on the page (a tab row, a pager).
              aria-label="Sidebar"
              // Expanded, one 2px rhythm runs through rows *and* between groups:
              // the 32px heading block is what separates one group from the next.
              // Collapsed there are no headings, so the gap has to do that work.
              className={cn(
                "flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden",
                effectiveCollapsed ? "gap-3" : "gap-0.5",
              )}
            >
              {visibleSections.map(({ section, items }) => {
                return (
                  <section
                    key={section.id}
                    aria-label={section.label}
                    className="flex flex-col gap-0.5"
                  >
                    {/* A heading labels each group when expanded. Collapsed there is
                      no width for one, and an unlabeled group never had one, so in
                      both cases the rhythm above does the separating instead of a
                      rule: a divider between every pair of groups reads as five
                      lists rather than one rail. */}
                    {!effectiveCollapsed && section.label ? (
                      <p className={NAV_SECTION_HEADING_CLASS}>
                        {section.label}
                      </p>
                    ) : null}
                    <div className="flex flex-col gap-0.5">
                      {items.map((item) =>
                        isHeld(item) ? (
                          <div
                            key={item.to}
                            aria-hidden
                            className={`${navRowClass({ isCollapsed: effectiveCollapsed })} invisible`}
                          />
                        ) : item.children ? (
                          <NavGroup
                            key={item.to}
                            item={item}
                            currentPath={pathname}
                            onNavigate={closeMobileNav}
                            isVisible={isVisible}
                            isCollapsed={effectiveCollapsed}
                          />
                        ) : (
                          // Highlighted from the registry's own answer rather than
                          // from `activeProps`, whose default match is a prefix
                          // one: on `/organization/members` that lights up
                          // "General" as well, since `/organization` is its parent
                          // route. `navItemForPath` prefers the exact entry, and a
                          // future child route (`/routing/new`) still resolves to
                          // its parent, which is the highlight that route wants.
                          // A page with no row selects the row that stands
                          // for it (`railPathForPath`).
                          <NavRowLink
                            key={item.to}
                            to={item.to}
                            label={item.label}
                            icon={item.icon}
                            isActive={railPathForPath(pathname) === item.to}
                            isCollapsed={effectiveCollapsed}
                            // Tapping a destination dismisses the mobile drawer so
                            // the page it landed on is visible, not behind it.
                            onNavigate={closeMobileNav}
                          />
                        ),
                      )}
                    </div>
                  </section>
                )
              })}
            </nav>
            {/* Docked at the foot of the nav, in the column's flow, so the
                nav's own scroller gives up the space and the panel covers
                nothing. The column's `gap-3` is the 12px above and below. */}
            {isMobile ? null : (
              <StarPrompt mode="docked" isCollapsed={effectiveCollapsed} />
            )}
            {/* The organization's limit and how much of it is spent, for the
                people who can change it. */}
            {effectiveCollapsed ? null : (
              <TeamBudget onNavigate={closeMobileNav} />
            )}
            <SidebarFooterSlot
              isCollapsed={effectiveCollapsed}
              onNavigate={closeMobileNav}
            />
            {/* The rail's closing band, and the mirror of the scope band at its
              top: 56px, a rule on the section tier running the rail's full
              width, and a flat row inside it. The two ends of the rail are
              then the same shape, and the account control reads as the chrome
              it is rather than as one more destination in the group above it.
              The way onto the organization and deployment rails, and the
              appearance and sign-out rows, are in its menu.

              `-mx-3` so the rule runs the rail's full width and meets its right
              border, while the rows above keep the rail's padding: a rule that
              stops short of the edge reads as a box's border rather than as a
              division of the rail. */}
            <div className="-mx-3 flex h-14 shrink-0 items-center border-t border-border">
              <AccountMenu
                isCollapsed={effectiveCollapsed}
                onOpenFeedback={() => {
                  closeMobileNav()
                  setFeedbackOpen(true)
                }}
                triggerRef={accountTriggerRef}
                // Below `md` the Deployment row, and the Organization row from
                // the workspace rail, open a level inside the drawer instead of
                // navigating: the popover they live in is gone by the time the
                // level renders, so the rail has to take over rather than the
                // route. From any other rail the level would add nothing to
                // return to, so the Organization row navigates.
                onOpenOrganizationLevel={
                  isMobile && railContext === "workspace"
                    ? () => setMobileRailLevel("organization")
                    : undefined
                }
                onOpenDeploymentLevel={
                  isMobile ? () => setMobileRailLevel("deployment") : undefined
                }
                // Absent for someone who does not manage the organization: it
                // is the one destination the design hides outright rather than
                // degrading to read-only.
                organizationLanding={
                  managesOrganization ? organizationTo : undefined
                }
                onOrganizationNavigate={() => {
                  recordNavigation(organizationTo, pathname === organizationTo)
                  closeMobileNav()
                  // The row lives in a popover that unmounts with this tap, so
                  // focus is not inside the drawer for the return below to find.
                  returnFocusToToggleRef.current = isMobile
                }}
                // Absent when that rail has no rows this caller may have, so
                // the control and the rail it opens cannot disagree: the same
                // `isVisible` answers both.
                deploymentLanding={
                  visibleNavSections(DEPLOYMENT_NAV_SECTIONS, isVisible)
                    .length > 0
                    ? (deploymentLanding?.to ?? "/settings")
                    : undefined
                }
              />
            </div>
          </div>
        </aside>
        {/* The right-hand pane: the header sits beside the rail rather than above
            it, which is what lets the sidebar run the full height of the window. */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header
            // The design's top bar sits on the page ground rather than on a
            // card fill, so the rail is the only chrome that reads as a surface.
            className="flex min-h-14 shrink-0 items-center gap-4 border-b border-border bg-background pr-5 pl-4"
          >
            <div className="flex min-w-0 flex-1 items-center gap-4">
              <button
                type="button"
                ref={toggleRef}
                onClick={() =>
                  mobileNavOpen ? closeMobileNav() : setMobileNavOpen(true)
                }
                aria-label={
                  mobileNavOpen ? "Close navigation" : "Open navigation"
                }
                aria-expanded={mobileNavOpen}
                aria-controls="app-sidebar"
                // `-ml-3` hands the glyph's 12px of side padding to the gutter,
                // so the bars rather than their box line up with the page title.
                className="-ml-3 flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-muted transition-colors hover:bg-surface-alt hover:text-foreground md:hidden"
              >
                {mobileNavOpen ? (
                  <FiX aria-hidden="true" className="size-5" />
                ) : (
                  <FiMenu aria-hidden="true" className="size-5" />
                )}
              </button>
              {/* Collapse lives here, at the head of the content pane, rather
                  than floating on the rail's edge: the rail now runs the full
                  height of the window and has no edge above the fold to hang it
                  on. Desktop-only, as before; on mobile the drawer is dismissed
                  from the control to its left, which is why that control stays
                  visible under an open drawer. */}
              <button
                type="button"
                onClick={() => setCollapsed((value) => !value)}
                aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                aria-pressed={collapsed}
                title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                className="-ml-1 hidden h-8 w-8 shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:bg-surface-alt hover:text-foreground md:flex"
              >
                <FiSidebar aria-hidden="true" className="size-4" />
              </button>
            </div>
            {/* The phone's balance: `TopBarActions` and the wallet slot in it
                are hidden below `md`. `empty:` keeps an empty slot out of the
                header's gap. */}
            <div className="flex shrink-0 items-center empty:hidden md:hidden">
              <MobileWalletNavSlot />
            </div>
            <TopBarActions
              onOpenFeedback={() => setFeedbackOpen(true)}
              feedbackTriggerRef={feedbackTriggerRef}
            />
          </header>
          <main
            ref={mainRef}
            id="main-content"
            // tabIndex={-1} lets the skip link move focus here programmatically
            // without adding the region itself to the natural tab order.
            tabIndex={-1}
            inert={backgroundInert}
            // The page never scrolls sideways; content meant to (a wide table)
            // carries its own scroller. This is the backstop, not the fix: the
            // 390px e2e check measures overflow under it. Not `overflow-x-clip`,
            // which computes to `hidden` beside `overflow-y: auto` anyway.
            className="flex-1 overflow-x-hidden overflow-y-auto focus:outline-none"
            onTouchStart={
              isMobile && !mobileNavOpen
                ? (e) => {
                    // Ignore multi-touch; clear any stale gesture first.
                    swipeStartXRef.current = null
                    swipeStartYRef.current = null
                    swipeTouchIdRef.current = null
                    if (e.touches.length !== 1) return
                    const touch = e.touches[0]
                    // Only begin tracking a swipe that starts near the left
                    // edge (within 30px), where a nav-open gesture belongs.
                    if (!touch || touch.clientX > 30) return
                    // Skip if the touch lands inside a horizontally scrollable
                    // element, so a table or chart swipe does not also open the
                    // drawer. Walk the target's ancestor chain looking for any
                    // element that scrolls horizontally.
                    let node = e.target as Element | null
                    while (node && node !== e.currentTarget) {
                      const style = window.getComputedStyle(node)
                      const overflowX = style.overflowX
                      if (
                        (overflowX === "auto" || overflowX === "scroll") &&
                        node.scrollWidth > node.clientWidth
                      ) {
                        return
                      }
                      node = node.parentElement
                    }
                    swipeStartXRef.current = touch.clientX
                    swipeStartYRef.current = touch.clientY
                    swipeTouchIdRef.current = touch.identifier
                  }
                : undefined
            }
            onTouchEnd={
              isMobile && !mobileNavOpen
                ? (e) => {
                    const startX = swipeStartXRef.current
                    const startY = swipeStartYRef.current
                    const touchId = swipeTouchIdRef.current
                    swipeStartXRef.current = null
                    swipeStartYRef.current = null
                    swipeTouchIdRef.current = null
                    if (startX === null || startY === null || touchId === null)
                      return
                    // Match the ending contact to the one that started the
                    // gesture by identifier, so a second finger lifting does
                    // not trigger the drawer.
                    const touch = Array.from(e.changedTouches).find(
                      (t) => t.identifier === touchId,
                    )
                    if (!touch) return
                    // Open the drawer when the finger has moved at least 50px
                    // to the right without drifting more than 75px vertically,
                    // so an upward scroll near the edge does not trigger it.
                    const dx = touch.clientX - startX
                    const dy = Math.abs(touch.clientY - startY)
                    if (dx >= 50 && dy < 75) {
                      setMobileNavOpen(true)
                    }
                  }
                : undefined
            }
            onTouchCancel={
              isMobile && !mobileNavOpen
                ? () => {
                    swipeStartXRef.current = null
                    swipeStartYRef.current = null
                    swipeTouchIdRef.current = null
                  }
                : undefined
            }
          >
            {/* First in `main`, which is what scrolls, so the band can pin
                itself to the top of the pane while the page moves under it. */}
            <ConnectionStatus />
            <div className="mx-auto flex max-w-[112.5rem] flex-col gap-6 px-4 pt-5 pb-[calc(1.25rem+max(var(--shell-corner-clearance),var(--star-prompt-clearance)))] md:px-6 md:pt-6 md:pb-[calc(1.5rem+max(var(--shell-corner-clearance),var(--star-prompt-clearance)))]">
              {access === "blocked" ? (
                <Navigate to="/" replace />
              ) : access === "pending" || answerIsStillComing ? (
                <PendingPage />
              ) : routeIsGatedOff ? (
                <EmptyState
                  // The leaf's name, not the group's: someone who followed a
                  // link to Guardrails should not be told "Routing" is missing.
                  // `navLabelForPath` answers for every registered path, and only
                  // a registered path can be gated off, so the fallback is there
                  // for the type rather than for a case that happens.
                  title={`${navLabelForPath(pathname) ?? currentItem?.label ?? "That page"} is not available here`}
                  description="This deployment does not serve that page. Choose another page from the menu, or go back to Activity."
                  actionLabel={pathname === "/" ? undefined : "Go to Activity"}
                  onAction={() => void navigate({ to: "/" })}
                />
              ) : (
                <Outlet />
              )}
            </div>
          </main>
          {/* Floating over the page on a phone, a sibling of `main` rather than
              portalled: the drawer is what covers it, and `inert` is what keeps
              the covered panel out of the tab order and the accessibility tree
              while it does. */}
          {isMobile ? (
            <StarPrompt
              mode="floating"
              isActivityRoute={pathname === "/"}
              inert={backgroundInert}
            />
          ) : null}
        </div>
      </div>
      {feedback_enabled ? (
        <FeedbackDialog
          isOpen={feedbackOpen}
          onOpenChange={setFeedbackOpen}
          // Below `md` the drawer has closed by then, and the menu row inside it
          // with it, so the control that reopens the drawer takes focus.
          returnFocusRef={isMobile ? toggleRef : feedbackTriggerRef}
          email={caller?.email?.trim() || null}
        />
      ) : null}
    </div>
  )
}
