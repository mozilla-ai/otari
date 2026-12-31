import { Link } from "@tanstack/react-router"
import { act, cleanup, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { useState } from "react"
import {
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest"
import { AppShell } from "@/app/AppShell"
import { navItemForPath } from "@/app/nav/registry"
import { navRowClass } from "@/app/nav/rowStyles"
import { Provider } from "@/app/provider"
import type {
  CallerOrganizationMembership,
  DeploymentBootstrap,
  GatewaySettings,
  OrganizationSpendCeiling,
} from "@/client"
import { useOpenCreateKey } from "@/features/keys/openCreateKey"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import type { Entitlements } from "@/shared/hooks/useEntitlements"
import {
  BASE_CAPABILITIES,
  EntitlementProvider,
} from "@/shared/hooks/useEntitlements"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import {
  bootstrap,
  callerOrganizationMembership,
  organizationContext,
  organizationSpendCeiling,
  SURFACES,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

// The telemetry seam, replaced the way a superset build's alias replaces it: the
// base module records nothing, so a navigation is only observable through a
// stand-in.
vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
})

// jsdom has no layout engine, so `md:hidden` / responsive classes never take
// effect. The mobile-vs-desktop branch keys off window.matchMedia instead, which
// jsdom also does not implement, so tests drive it through this stub. The stub
// captures listeners so a viewport change can be simulated.
function mockMatchMedia(matches: boolean, options: { legacy?: boolean } = {}) {
  const listeners = new Set<(event: MediaQueryListEvent) => void>()
  const mql: Record<string, unknown> = {
    matches,
    media: "",
    onchange: null,
    // Deprecated Safari < 14 API; always present.
    addListener: (cb: (event: MediaQueryListEvent) => void) =>
      listeners.add(cb),
    removeListener: (cb: (event: MediaQueryListEvent) => void) =>
      listeners.delete(cb),
    dispatchEvent: () => true,
  }
  // `legacy` omits the modern API so the component must fall back to addListener.
  if (!options.legacy) {
    mql.addEventListener = (
      _type: string,
      cb: (event: MediaQueryListEvent) => void,
    ) => listeners.add(cb)
    mql.removeEventListener = (
      _type: string,
      cb: (event: MediaQueryListEvent) => void,
    ) => listeners.delete(cb)
  }
  vi.stubGlobal("matchMedia", vi.fn().mockReturnValue(mql))
  return { mql, listeners }
}

// Settings is a row of the account menu. On the desk it is a link; in the
// drawer, from the workspace rail, it opens the settings rail as a level, so it
// is a button there.
async function enterSettings(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: /^Account:/ }))
  await user.click(await screen.findByRole("link", { name: "Settings" }))
}

async function openSettingsLevel(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: /^Account:/ }))
  await user.click(await screen.findByRole("button", { name: "Settings" }))
}

/** One group of the settings rail, by its name. */
function group(name: string) {
  return within(
    within(screen.getByRole("navigation", { name: "Sidebar" })).getByRole(
      "region",
      { name },
    ),
  )
}

// AppShell is the root route's component in the real tree, so it renders its
// page through an <Outlet>. Here it is the component under test and the pages
// are the router's children, which is what makes clicking a nav link swap them.
function renderShell(
  deployment: DeploymentBootstrap = bootstrap(),
  options: {
    entitlements?: Partial<Entitlements>
    url?: string
    settings?: GatewaySettings
    /** The caller's membership, for the controls that gate on their role. */
    context?: Parameters<typeof organizationContext>[0]
    /** The organizations the caller belongs to, for the organization switcher. */
    memberships?: CallerOrganizationMembership[]
    /** Whether the deployment administration surface admits this caller. */
    operator?: boolean
    /** The caller belongs to no organization, so the context read 404s. */
    noOrganization?: boolean
    /** What the route at `url` renders. */
    page?: ReactElement
    /** The organization's spend ceilings, for the rail's team budget. */
    spendCeilings?: OrganizationSpendCeiling[]
  } = {},
) {
  const entitlements: Entitlements = {
    capabilities: BASE_CAPABILITIES,
    isLoading: false,
    ...options.entitlements,
  }
  const url = options.url ?? "/"
  // The shell reads the organization context to decide whether to offer the way
  // into that rail, and the switcher reads it for the names it shows. The
  // switcher additionally reads the caller's own memberships, which is a
  // different shape (`{ data, count }`), and the pricing alarm reads settings,
  // so this answers per path rather than handing every request one body.
  const memberships = options.memberships ?? [callerOrganizationMembership()]
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input)
    // The caller axis is a field on the membership context now (see the
    // fall-through below), so this stays only for the page behind the
    // operator-only route, which asks the surface's own gate for its refusal
    // panel. Answered from the same option, because a harness that could tell
    // the rail one thing and the page another would be describing a deployment
    // that does not exist.
    if (path.startsWith(`${API_ROOT}/admin/access`)) {
      return Response.json({ granted: options.operator ?? true })
    }
    if (path.startsWith(`${API_ROOT}/admin/users`)) {
      return Response.json({ data: [], count: 0 })
    }
    if (path.startsWith(`${API_ROOT}/organizations/me/memberships`)) {
      return Response.json({ data: memberships, count: memberships.length })
    }
    if (path.includes(`${API_ROOT}/settings`)) {
      return Response.json(options.settings ?? SETTINGS_WITH_PRICING)
    }
    if (options.noOrganization && path === `${API_ROOT}/organizations/me`) {
      return Response.json(
        { detail: "Organization not found" },
        { status: 404 },
      )
    }
    // The membership context, which carries the caller axis. An operator by
    // default, because eight deployment-wide rows declare that axis and every case
    // below that is about the *surface* or *entitlement* axis wants a whole
    // sidebar to reason about; `options.context` still wins where a case names
    // the field itself.
    if (path === `${API_ROOT}/organizations/me`) {
      return Response.json(
        organizationContext({
          deployment_operator: options.operator ?? true,
          ...options.context,
        }),
      )
    }
    if (
      options.spendCeilings &&
      path.startsWith(`${API_ROOT}/organizations/me/spend-ceilings`)
    ) {
      return Response.json({
        data: options.spendCeilings,
        count: options.spendCeilings.length,
      })
    }
    // The aliases are a bare list, read by the Create API key dialog.
    if (path.includes("/aliases")) return Response.json([])
    // Everything else the chrome reads is a list as far as the rail is
    // concerned, and an empty one draws nothing.
    return Response.json({ data: [], count: 0 })
  })
  return renderWithRouter(options.page ?? <div>PAGE CONTENT</div>, {
    url,
    shell: (
      <Provider>
        <DeploymentProvider value={deployment}>
          <EntitlementProvider value={entitlements}>
            {/* The shell reads the selected workspace for its switcher and its
                way back out of the organization rail. */}
            <SelectedWorkspaceProvider>
              <AppShell />
            </SelectedWorkspaceProvider>
          </EntitlementProvider>
        </DeploymentProvider>
      </Provider>
    ),
    // The harness already mounts the component under test at `url`, so a probe
    // for that same path would be a duplicate route.
    //
    // Home, so a page that sends its visitor there is visible. And
    // `/organization`, because the shell asks the router who may open that page
    // before it draws the Organization row; an address the router does not
    // serve reads as ungated.
    routes: [
      { path: "/", element: <div>HOME PAGE</div> },
      { path: "/account", element: <div>ACCOUNT PAGE</div> },
      // Declared as the real tree declares it, since who may open it is read
      // from the matched route and its id.
      { path: "/workspaces/$workspaceId", element: <div>WORKSPACE PAGE</div> },
      { path: "/organization", element: <div>ORG SETTINGS PAGE</div> },
      { path: "/organization/members", element: <div>MEMBERS PAGE</div> },
      {
        path: "/organization/provider-keys",
        element: <div>ORG PROVIDER KEYS PAGE</div>,
      },
    ].filter((route) => route.path !== url),
  })
}

const SETTINGS_WITH_PRICING: GatewaySettings = {
  version: "1.0.0",
  model_discovery: true,
  default_pricing: true,
  require_pricing: false,
  master_key_source: "configured",
  secret_key_configured: true,
  config: [],
}

// require_pricing on with default_pricing off is what raises the alarm.
const SETTINGS_NEEDING_PRICING: GatewaySettings = {
  ...SETTINGS_WITH_PRICING,
  default_pricing: false,
  require_pricing: true,
}

describe("AppShell responsive layout", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("keeps the sidebar an off-canvas drawer on mobile, toggled from the header", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    const { container } = await renderShell()

    const aside = container.querySelector("aside")
    // Off-canvas by default so it does not squash the page's content.
    expect(aside?.className).toContain("-translate-x-full")
    // Absolute within the row the header leads, not fixed to the viewport: the
    // banners above that row are in flow, so a viewport offset left the drawer
    // over the top of the header by however tall they were, covering the one
    // control that closes it.
    expect(aside?.className).toContain("absolute")
    expect(aside?.className).not.toContain("fixed")
    expect(aside?.parentElement?.className).toContain("relative")

    const toggle = screen.getByRole("button", { name: "Open navigation" })
    expect(toggle).toHaveAttribute("aria-expanded", "false")

    await user.click(toggle)

    expect(
      screen.getByRole("button", { name: "Close navigation" }),
    ).toHaveAttribute("aria-expanded", "true")
    expect(aside?.className).toContain("translate-x-0")
  })

  it("draws the desk's rows in the mobile drawer, and offers Playground from the account menu", async () => {
    // Below `md` the top bar that links Playground is hidden, and the account
    // menu, which the drawer contains, carries it instead of a rail row.
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    await within(sidebar).findByRole("link", { name: "API keys" })
    expect(
      within(sidebar)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Activity",
      "Traces",
      "People",
      "Guardrails",
      "Routing",
      "Models",
      "Tools",
      "MCP servers",
      "API keys",
    ])

    await user.click(screen.getByRole("button", { name: /^Account:/ }))
    expect(await screen.findByRole("link", { name: "Playground" })).toHaveClass(
      "md:hidden",
    )
  })

  it("leaves Playground out of the desktop rail", async () => {
    // The top bar links it there.
    mockMatchMedia(false)
    await renderShell()

    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    await within(sidebar).findByRole("link", { name: "Models" })
    expect(
      within(sidebar).queryByRole("link", { name: "Playground" }),
    ).not.toBeInTheDocument()
  })

  it("keeps the mobile drawer controls usable while pricing needs attention", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell(undefined, { settings: SETTINGS_NEEDING_PRICING })

    const warning = await screen.findByText(
      /Requests are rejected until pricing/,
    )
    // Out of flow, so the alarm overlays the shell rather than displacing it.
    expect(warning.closest("main")).toBeNull()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await user.click(screen.getByRole("button", { name: "Close navigation" }))

    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toBeInTheDocument()
  })

  it("dismisses the mobile drawer after navigating to a destination", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization" })

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await user.click(await screen.findByRole("button", { name: "Providers" }))
    await user.click(await screen.findByRole("link", { name: "Inference" }))

    expect(
      await screen.findByText("ORG PROVIDER KEYS PAGE"),
    ).toBeInTheDocument()
    expect(document.title).toBe("Inference · Otari")
    // Navigating closes the drawer so the page it landed on is not hidden behind it.
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
  })

  it("marks only the current page's nav link as active", async () => {
    // Worth pinning because the router decides this, not the shell: a link is
    // active when its route is in the current match chain, so "/" lights only on
    // the index rather than on every page under it. Nothing in the shell opts
    // into that, which is precisely why a well-meant `activeOptions` could take
    // it away without looking wrong.
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    // On the index first, because that is the half the comment above is about:
    // "/" lights here and must stop lighting once a page under it is open.
    expect(document.title).toBe("Activity · Otari")
    expect(screen.getByRole("link", { name: "Activity" })).toHaveAttribute(
      "aria-current",
      "page",
    )

    await enterSettings(user)
    await user.click(await screen.findByRole("button", { name: "Providers" }))
    const inference = await screen.findByRole("link", { name: "Inference" })
    expect(inference).not.toHaveAttribute("aria-current")

    await user.click(inference)

    expect(
      await screen.findByText("ORG PROVIDER KEYS PAGE"),
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Inference" })).toHaveAttribute(
      "aria-current",
      "page",
    )
    expect(
      group("Organization").getByRole("link", { name: "General" }),
    ).not.toHaveAttribute("aria-current")
  })

  it("renders the rail at one fixed width (not a drawer) on desktop", async () => {
    mockMatchMedia(false)
    const { container } = await renderShell()

    const aside = container.querySelector("aside")
    // Desktop keeps the in-flow rail rather than an overlay, and it is one
    // width: no inline style, because nothing drags it any more.
    expect(aside?.className).not.toContain("absolute")
    expect(aside?.className).toContain("w-[15rem]")
    expect(aside?.getAttribute("style")).toBeNull()
    expect(
      screen.queryByRole("separator", { name: "Resize sidebar" }),
    ).toBeNull()
  })

  it("collapses to the narrow rail rather than to a remembered width", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    const { container } = await renderShell()

    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }))
    expect(container.querySelector("aside")?.className).toContain("w-[4.5rem]")
  })

  it("resets the submenu and preserves focus across the mobile breakpoint", async () => {
    const { listeners } = mockMatchMedia(true)
    const user = userEvent.setup()
    const { container } = await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)
    expect(
      await screen.findByRole("link", { name: "Members & roles" }),
    ).toBeInTheDocument()

    // Simulate crossing to a desktop viewport.
    act(() => {
      listeners.forEach((cb) => {
        cb({ matches: false } as MediaQueryListEvent)
      })
    })

    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
    // The focused submenu control unmounted, but focus stays on the navigation
    // landmark rather than falling back to the document body.
    expect(container.querySelector("aside")).toHaveFocus()

    // Returning to mobile and reopening starts at the workspace level. The
    // submenu belongs to the drawer that framed it and cannot survive the
    // breakpoint transition.
    act(() => {
      listeners.forEach((cb) => {
        cb({ matches: true } as MediaQueryListEvent)
      })
    })
    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    expect(
      await screen.findByRole("link", { name: "API keys" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Members & roles" })).toBeNull()
  })

  it("closes the drawer on Escape and restores focus to the toggle", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    const toggle = screen.getByRole("button", { name: "Open navigation" })
    await user.click(toggle)
    expect(
      screen.getByRole("button", { name: "Close navigation" }),
    ).toHaveAttribute("aria-expanded", "true")

    await user.keyboard("{Escape}")

    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
    // Focus returns to the trigger so a keyboard user is not dropped to the top.
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveFocus()
  })

  it("fills the viewport below the top bar rather than floating over the page", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    const { container } = await renderShell()

    // The design's drawer is the width of the phone, starting under the top bar.
    // There is therefore nothing behind it to dim, which is why the backdrop that
    // used to dismiss it is gone: the control in that bar is what closes it.
    await user.click(screen.getByRole("button", { name: "Open navigation" }))

    const aside = container.querySelector("aside")!
    expect(aside.className).toContain("w-full")
    expect(aside.className).toContain("top-14")
    expect(container.querySelector(".fixed.inset-0")).toBeNull()
  })

  it("ends the page with room for a control fixed to the corner", async () => {
    const { container } = await renderShell()

    // A superset sets `--shell-corner-clearance` while it pins something to the
    // bottom-right corner, and the shell's own floating star prompt sets
    // `--star-prompt-clearance`, so the end of a page scrolls out from under
    // either. The padding takes the larger of the two.
    const content = container.querySelector("#main-content > div")!
    expect(content.className).toContain(
      "pb-[calc(1.25rem+max(var(--shell-corner-clearance),var(--star-prompt-clearance)))]",
    )
    expect(content.className).toContain(
      "md:pb-[calc(1.5rem+max(var(--shell-corner-clearance),var(--star-prompt-clearance)))]",
    )
  })

  it("marks the drawer inert while closed so its links leave the tab order", async () => {
    mockMatchMedia(true)
    const { container } = await renderShell()

    // Off-canvas and inert by default: the nav is not reachable until opened.
    expect(container.querySelector("aside")).toHaveAttribute("inert")
    expect(container.querySelector("aside")).toHaveAttribute(
      "aria-label",
      "Navigation",
    )
  })

  it("makes the page inert while the drawer is open, and leaves the top bar live", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    const { container } = await renderShell()

    const header = container.querySelector("header")!
    const main = container.querySelector("main")!
    expect(main).not.toHaveAttribute("inert")

    await user.click(screen.getByRole("button", { name: "Open navigation" }))

    // The page behind the drawer goes inert, which is what keeps controls nobody
    // can see out of the tab order and the accessibility tree. The top bar does
    // not: the control that closes the drawer is in it, and inerting it would
    // strand a keyboard user with only Escape.
    expect(main).toHaveAttribute("inert")
    expect(header).not.toHaveAttribute("inert")
  })

  it("moves focus to the main region via the skip link without changing the route", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    const { container } = await renderShell()

    // The skip link is the first tab stop so keyboard users reach the page body
    // without traversing the whole nav.
    await user.tab()
    const skip = screen.getByRole("button", { name: "Skip to main content" })
    expect(skip).toHaveFocus()

    await user.keyboard("{Enter}")

    const main = container.querySelector("main")!
    expect(main).toHaveFocus()
    // Focus moved without navigating away: the index route is still rendered.
    expect(screen.getByText("PAGE CONTENT")).toBeInTheDocument()
  })

  it("makes the skip link inert while the drawer is open, matching its target", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    const skip = screen.getByRole("button", { name: "Skip to main content" })
    // Live before the modal opens: it is the keyboard user's fast path to content.
    expect(skip).not.toHaveAttribute("inert")

    await user.click(screen.getByRole("button", { name: "Open navigation" }))

    // With the drawer open, main is inert, so focusing it would no-op. The skip
    // link goes inert too rather than sitting live in front of the modal as a
    // dead control an AT cursor reaches first.
    expect(skip).toHaveAttribute("inert")
  })

  it("hides the decorative nav icons from assistive tech", async () => {
    mockMatchMedia(false)
    const { container } = await renderShell()

    // Each nav link carries a visible text label, so its leading glyph is
    // decorative and must not be announced twice. Every SVG in the shell is marked
    // aria-hidden to match the rest of the codebase's convention.
    const icons = container.querySelectorAll("svg")
    expect(icons.length).toBeGreaterThan(0)
    icons.forEach((icon) => {
      expect(icon).toHaveAttribute("aria-hidden")
    })
  })

  it("links to the documentation site from the top bar", async () => {
    mockMatchMedia(false)
    await renderShell()

    // In the top bar, where the design puts it, rather than inside the account
    // menu: the docs are read alongside a page rather than instead of one.
    const guideLink = await screen.findByRole("link", { name: "Docs" })
    expect(guideLink).toHaveAttribute("href", "https://docs.otari.ai/")
  })

  it("subscribes via the legacy matchMedia API when addEventListener is absent", async () => {
    // Safari < 14 exposes only addListener/removeListener; the shell must still
    // react to breakpoint changes rather than throwing on a missing method.
    const { listeners } = mockMatchMedia(true, { legacy: true })
    await renderShell()

    // The component registered through addListener, so the captured set is live.
    expect(listeners.size).toBeGreaterThan(0)
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toBeInTheDocument()

    act(() => {
      listeners.forEach((cb) => {
        cb({ matches: false } as MediaQueryListEvent)
      })
    })

    // A desktop-width change still flips the layout off the mobile drawer.
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
  })
})

describe("AppShell for a caller with no organization", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("draws the index alone, and offers only Account in Settings", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { noOrganization: true })

    const sidebar = await screen.findByRole("navigation", { name: "Sidebar" })
    expect(
      await within(sidebar).findByRole("link", { name: "Activity" }),
    ).toBeInTheDocument()
    // A 404 is no organization, not an unavailable context, which would fail
    // open onto the operator rows and the organization ones.
    expect(within(sidebar).getAllByRole("link")).toHaveLength(1)
    // There is no workspace to mint a key in, and the server would refuse it.
    expect(screen.queryByRole("button", { name: "Create API key" })).toBeNull()

    await enterSettings(user)
    expect(await screen.findByText("ACCOUNT PAGE")).toBeInTheDocument()
    expect(
      within(screen.getByRole("navigation", { name: "Sidebar" }))
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual(["Account settings"])
    expect(
      screen.getByRole("link", { name: "Back to workspace" }),
    ).toBeInTheDocument()
  })
})

// A chrome destination, which no registry entry declares: the rails draw no
// row for it, so the shell has to name and frame it from `CHROME_PAGE_LABELS`.
describe("a chrome page in the shell", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("draws no breadcrumb trail over the page", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/account" })

    await screen.findByRole("navigation", { name: "Sidebar" })
    expect(screen.queryByRole("navigation", { name: "Breadcrumb" })).toBeNull()
  })

  it("titles the tab", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/account" })

    await waitFor(() => expect(document.title).toBe("Account · Otari"))
  })
})

describe("the rail's closing rules", () => {
  // The rail ends in the account band, which draws the one rule above it. A
  // second rule from a block around it would land 4px from the band's and read
  // as a single doubled hairline, which is what a reader reported.
  const bandOf = () => {
    const band = screen
      .getByRole("button", { name: /^Account:/ })
      .closest("div.border-t")
    if (!band) throw new Error("the account control is in no band")
    return band as HTMLElement
  }

  it.each([
    ["the workspace rail", "/"],
    ["the settings rail", "/organization/members"],
  ])("closes %s with the band's rule alone", async (_name, url) => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url })

    await screen.findByRole("button", { name: /^Account:/ })
    const band = bandOf()
    expect(band).toHaveClass("border-t", "h-14")
    // Nothing between the band and the rail's edge draws a rule of its own.
    expect(band.parentElement).not.toHaveClass("border-t")
    expect(band.parentElement?.lastElementChild).toBe(band)
    expect(band.previousElementSibling?.className ?? "").not.toMatch(
      /\bborder-b\b/,
    )
    expect(
      screen.queryByRole("link", { name: /^Organization$/ }),
    ).not.toBeInTheDocument()
  })
})

describe("the shell's outer box", () => {
  // Found by walking up from the content region rather than by its classes, so
  // the search cannot assert what it is looking for.
  const outerBoxOf = (container: HTMLElement) => {
    const main = container.querySelector("main#main-content")
    if (!main) throw new Error("the shell rendered no content region")
    let box = main as HTMLElement
    while (box.parentElement && box.parentElement !== container) {
      box = box.parentElement
    }
    return box
  }

  // `overflow: hidden` here would make this box a scroll container that focus
  // can scroll, taking the top bar and the rail off screen with no scrollbar
  // and no wheel to bring them back. jsdom computes no layout, so what is
  // pinned is the class that causes it; e2e/parity.models.spec.ts covers the
  // behavior in a browser.
  it("clips its overflow instead of becoming a scroll container", async () => {
    mockMatchMedia(false)
    const { container } = await renderShell()

    const box = outerBoxOf(container)
    expect(box).toHaveClass("overflow-clip")
    expect(box).not.toHaveClass("overflow-hidden")
  })
})

describe("AppShell surface gating", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("renders every destination the deployment serves", async () => {
    mockMatchMedia(false)
    await renderShell()
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    // The rail beyond Home waits on the membership read.
    await within(sidebar).findByRole("link", { name: "API keys" })
    // Every label, not a sample: a surface misspelled on a NAV entry hides that
    // destination in every deployment, and only the full list catches it. Kept
    // as an exact comparison rather than a loop of presence checks, because a
    // subset check keeps passing while the list quietly stops being every label.
    expect(
      within(sidebar)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Activity",
      "Traces",
      "People",
      "Guardrails",
      "Routing",
      "Models",
      "Tools",
      "MCP servers",
      "API keys",
    ])
    // One level: no row on this rail is a group.
    expect(within(sidebar).queryAllByRole("button")).toEqual([])
  })

  it("renders every organization destination on that rail", async () => {
    mockMatchMedia(false)
    // Same reasoning as above, for the other context: the organization rail is
    // its own registry, and nothing else compares it against a full list.
    await renderShell(bootstrap(), { url: "/organization/members" })
    // Awaited so the rail has settled before the snapshot below.
    await within(
      screen.getByRole("navigation", { name: "Sidebar" }),
    ).findByRole("button", { name: "Providers" })

    expect(
      within(screen.getByRole("navigation", { name: "Sidebar" }))
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Account settings",
      "Workspaces",
      "Members & roles",
      "Email domains",
      "Single sign-on",
      "Spend & budgets",
      "Model & provider access",
      "MCP servers",
      "Guardrails",
      "General",
    ])
    // Providers nests the organization's two kinds of provider key, and the
    // deployment's group is shut under its heading.
    expect(
      within(screen.getByRole("navigation", { name: "Sidebar" }))
        .getAllByRole("button")
        .map((button) => button.textContent),
    ).toEqual(["Providers", "Deployment"])
    expect(
      within(screen.getByRole("navigation", { name: "Sidebar" })).queryByRole(
        "link",
        { name: "Accounts" },
      ),
    ).toBeNull()
    expect(screen.getByText("Organization")).toBeInTheDocument()
  })

  it("sends the organization's Providers rows to its two key pages", async () => {
    mockMatchMedia(false)
    // The registry test reads the declaration and the pages' own tests render
    // them without a rail, so nothing else asserts the rail draws them.
    await renderShell(bootstrap(), { url: "/organization/members" })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    const user = userEvent.setup()
    await user.click(
      await within(sidebar).findByRole("button", { name: "Providers" }),
    )
    const inference = await within(sidebar).findByRole("link", {
      name: "Inference",
    })
    expect(inference).toHaveAttribute("href", "/organization/provider-keys")
    expect(
      within(sidebar).getByRole("link", { name: "Web search" }),
    ).toHaveAttribute("href", "/organization/web-search-keys")
    expect(
      within(sidebar)
        .getAllByRole("link")
        .map((link) => link.textContent)
        .slice(-6),
    ).toEqual([
      "Inference",
      "Web search",
      "Model & provider access",
      "MCP servers",
      "Guardrails",
      "General",
    ])

    await user.click(inference)

    expect(
      await screen.findByText("ORG PROVIDER KEYS PAGE"),
    ).toBeInTheDocument()
  })

  it("hides a destination whose surface the deployment does not host", async () => {
    mockMatchMedia(false)
    // A surface the bootstrap omits takes its link with it.
    await renderShell(bootstrap({ surfaces: ["models", "settings"] }))

    // Awaited first, so the absences below are gated rows rather than rows
    // still waiting on the membership read.
    expect(
      await screen.findByRole("link", { name: "Models" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "API keys" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Tools" })).toBeNull()
    // Ungated and still present: the index is the deployment's front page.
    expect(screen.getByRole("link", { name: "Activity" })).toBeInTheDocument()
  })

  it("draws Routing only where the routing surface is hosted, and MCP servers with Tools", async () => {
    mockMatchMedia(false)
    const everything = ["models", "keys", "routing", "tools"]
    const rowsOf = async (surfaces: string[]) => {
      const view = await renderShell(bootstrap({ surfaces }))
      expect(
        await screen.findByRole("link", { name: "API keys" }),
      ).toBeInTheDocument()
      const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
      const names = within(sidebar)
        .getAllByRole("link")
        .map((link) => link.textContent)
      view.unmount()
      cleanup()
      return names
    }

    expect(await rowsOf(everything)).toEqual([
      "Activity",
      "Traces",
      "People",
      "Guardrails",
      "Routing",
      "Models",
      "Tools",
      "MCP servers",
      "API keys",
    ])
    expect(await rowsOf(everything.filter((one) => one !== "routing"))).toEqual(
      [
        "Activity",
        "Traces",
        "People",
        "Guardrails",
        "Models",
        "Tools",
        "MCP servers",
        "API keys",
      ],
    )
    expect(await rowsOf(everything.filter((one) => one !== "tools"))).toEqual([
      "Activity",
      "Traces",
      "People",
      "Guardrails",
      "Routing",
      "Models",
      "API keys",
    ])
  })

  it("drops a row whose surface is gated away, under the one Organization heading", async () => {
    mockMatchMedia(false)
    await renderShell(
      bootstrap({
        surfaces: SURFACES.filter((surface) => surface !== "budgets"),
      }),
      { url: "/organization/members" },
    )
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    await within(sidebar).findByRole("link", { name: "Members & roles" })

    expect(
      within(sidebar).queryByRole("link", { name: "Spend & budgets" }),
    ).toBeNull()
    for (const heading of ["People & access", "Cost & billing"]) {
      expect(within(sidebar).queryByText(heading)).toBeNull()
    }
    expect(within(sidebar).getByText("Organization")).toBeInTheDocument()
  })
})

describe("AppShell entitlement gating", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("gates no shipping destination on a capability, so the sidebar is whole", async () => {
    mockMatchMedia(false)
    // Withholding every capability changes nothing today: no base entry is
    // tagged with one, because the routing split ARCHITECTURE.md calls
    // provisional has not been decided. This is what starts failing the day
    // someone adds a tag without adding its name to BASE_CAPABILITIES, which
    // would silently drop a page from the sidebar of every gateway.
    await renderShell(bootstrap(), { entitlements: { capabilities: [] } })

    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    await within(sidebar).findByRole("link", { name: "API keys" })
    expect(
      within(sidebar)
        .getAllByRole("link")
        .map((link) => link.textContent),
    ).toEqual([
      "Activity",
      "Traces",
      "People",
      "Guardrails",
      "Routing",
      "Models",
      "Tools",
      "MCP servers",
      "API keys",
    ])
  })

  it("answers a gated-off destination with a panel, not the page", async () => {
    mockMatchMedia(false)
    // A bookmark or a shared URL still lands on the route after its link is
    // gone. Rendering the page anyway would fire requests the server refuses.
    // Driven from the surface axis, the only one a shipping entry declares;
    // useNavVisibility.test.tsx covers the other two on synthetic entries,
    // which is where they have users today.
    await renderShell(bootstrap({ surfaces: ["models"] }), {
      url: "/keys",
    })

    expect(
      await screen.findByText("API keys is not available here"),
    ).toBeInTheDocument()
    expect(screen.queryByText("PAGE CONTENT")).toBeNull()
    // The sidebar is behind a menu on a phone, so the panel carries its own way
    // out and its copy names the menu.
    expect(
      screen.getByText(/Choose another page from the menu/),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Go to Activity" }),
    ).toBeInTheDocument()
  })

  it("sends a caller who does not operate the deployment Home from an operator-only route", async () => {
    mockMatchMedia(false)
    // A page someone may not use is not a refusal panel for them, and not the
    // deployment's "not available here" panel either, which would be false:
    // the deployment serves it, to someone else.
    await renderShell(bootstrap(), {
      url: "/admin/accounts",
      operator: false,
    })

    expect(await screen.findByText("HOME PAGE")).toBeInTheDocument()
    expect(screen.queryByText("PAGE CONTENT")).toBeNull()
    expect(screen.queryByText("Accounts is not available here")).toBeNull()
  })

  it("answers the operator-only route with the panel when the surface is absent", async () => {
    mockMatchMedia(false)
    // The other half of that split, and the reason the page may call
    // `useDeploymentAdminAccess()` with no surface gate of its own: the route
    // declares `surface: "admin"`, so a deployment that does not host it never
    // reaches the page at all, and the caller axis is never asked.
    await renderShell(bootstrap({ surfaces: ["models"] }), {
      url: "/admin/accounts",
      operator: true,
    })

    expect(
      await screen.findByText("Accounts is not available here"),
    ).toBeInTheDocument()
    expect(screen.queryByText("PAGE CONTENT")).toBeNull()
    expect(
      vi
        .mocked(globalThis.fetch)
        .mock.calls.some((call) =>
          String(call[0]).includes(`${API_ROOT}/admin/access`),
        ),
    ).toBe(false)
  })

  it("adds the operator-only row to the rail once the caller is known to be one", async () => {
    mockMatchMedia(false)
    // The case rides on one row, so it is only as good as that row's gate, and
    // a row losing its gate is a registry edit that says nothing about this
    // file. So the premise is asserted rather than assumed.
    expect(
      navItemForPath("/admin/hosted-providers")?.operatorOnly,
    ).toBeDefined()
    await renderShell(bootstrap(), { operator: true, url: "/settings" })

    expect(
      await within(
        screen.getByRole("navigation", { name: "Sidebar" }),
      ).findByRole("link", { name: "Hosted providers" }),
    ).toBeInTheDocument()
  })

  it("highlights one link on a nested route, and names it correctly", async () => {
    mockMatchMedia(false)
    // /organization/members is a child route of /organization in the generated
    // tree, and both are entries on the organization rail. TanStack's own
    // `activeProps` matches a parent as active, so the sidebar would light up
    // both; the shell drives the highlight from navItemForPath instead, which
    // prefers the exact entry.
    await renderShell(bootstrap(), { url: "/organization/members" })

    const members = await screen.findByRole("link", { name: "Members & roles" })
    const parent = group("Organization").getByRole("link", { name: "General" })
    // The selected treatment, asserted as the classes because they are what a
    // reader of the rail actually sees; `aria-current` is covered separately.
    // The fill is `bg-surface-subtle`, the louder of the two rungs; hover takes
    // the quieter `surface-alt`, so a transient state cannot out-shout a
    // permanent one. The left edge is the part hover can never borrow, which is why it is
    // asserted here rather than left to `rowStyles.test.ts`: this is the test
    // that proves exactly one row wears it.
    expect(members.className).toContain("bg-surface-subtle")
    expect(members.className).toContain("border-foreground")
    expect(parent.className).not.toContain("bg-surface-subtle")
    expect(parent.className).not.toContain("border-foreground")
  })

  it("names a gated-off child route after the child, not its parent", async () => {
    mockMatchMedia(false)
    // Same prefix collision, seen from the panel: resolving the parent would
    // tell someone who followed a /organization/members link that
    // "General" is not available here.
    await renderShell(bootstrap({ surfaces: ["models"] }), {
      url: "/organization/members",
    })

    expect(
      await screen.findByText("Members & roles is not available here"),
    ).toBeInTheDocument()
  })

  it("still renders a destination that passes every axis", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/settings" })

    expect(await screen.findByText("PAGE CONTENT")).toBeInTheDocument()
  })

  it("leaves a path the registry does not declare alone", async () => {
    mockMatchMedia(false)
    // The account page is not a registered destination, so the registry has no
    // opinion on it and must not gate it away with the rest.
    await renderShell(bootstrap({ surfaces: [] }), {
      entitlements: { capabilities: [] },
      url: "/account",
    })

    expect(await screen.findByText("PAGE CONTENT")).toBeInTheDocument()
  })

  it("swaps the whole rail when the route is an organization destination", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/organization/members" })

    // The two rails never render together: entering the organization context
    // replaces the workspace nav rather than expanding a section inside it.
    expect(
      await screen.findByRole("link", { name: "Members & roles" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "API keys" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Traces" })).toBeNull()
  })

  it("offers a way into the settings rail, and a way back out", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    // In: a row of the account menu, not a nav section and not a footer row.
    const sidebar = await screen.findByRole("navigation", { name: "Sidebar" })
    expect(
      within(sidebar).queryByRole("link", { name: /^Settings/ }),
    ).toBeNull()
    await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    const enter = await screen.findByRole("link", {
      name: "Settings",
    })
    expect(enter).toHaveAttribute("href", "/account")
    // A link on the desk, where the rail it swaps to stays on screen to read.
    // The drawer's level trigger is the mobile shape of this row and must not
    // turn up beside it.
    expect(screen.queryByRole("button", { name: "Settings" })).toBeNull()
    // Out only exists on the other rail.
    expect(screen.queryByText(/^Back to /)).toBeNull()
  })

  it("opens the organization rail inside the mobile drawer rather than navigating", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)

    // The rail swapped, one level down inside the drawer: the organization's
    // destinations are all there to choose from, and the workspace's are not.
    expect(
      await screen.findByRole("link", { name: "Members & roles" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "API keys" })).toBeNull()
    // Nothing navigated, so the page behind the drawer is the one the menu was
    // opened from, and the drawer is still over it.
    expect(screen.getByText("PAGE CONTENT")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Close navigation" }),
    ).toHaveAttribute("aria-expanded", "true")
    // Focus follows the level, onto the control that leaves it again: the row
    // that opened it went with its popover, so without this a keyboard or AT
    // cursor would be dropped to the top of the document.
    expect(screen.getByRole("button", { name: /^Back to / })).toHaveFocus()
  })

  it("dismisses the drawer once a destination on that submenu is chosen", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)
    await user.click(
      await screen.findByRole("link", { name: "Members & roles" }),
    )

    // This is the tap that navigates, so this is the tap that closes.
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByText("PAGE CONTENT")).toBeNull()
    // And the rail is now the organization one because the route says so, which
    // is what the way back out belongs to.
    expect(
      await screen.findByRole("link", { name: /^Back to / }),
    ).toBeInTheDocument()
  })

  it("returns to the workspace menu from the submenu, without navigating", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)
    // A button, not the link the organization rail's own head is: the page
    // under the drawer never left the workspace, so there is nowhere to go.
    await user.click(screen.getByRole("button", { name: /^Back to / }))

    expect(
      await screen.findByRole("link", { name: "API keys" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Members & roles" })).toBeNull()
    expect(screen.getByText("PAGE CONTENT")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Close navigation" }),
    ).toHaveAttribute("aria-expanded", "true")
    // Focus comes back to the account control that opened the menu the level
    // was chosen from: the row itself closed with its popover.
    expect(screen.getByRole("button", { name: /^Account:/ })).toHaveFocus()
  })

  it("unwinds one level at a time on Escape", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)

    // The submenu first: taking the whole drawer would be the wrong amount of
    // dismissal when the row you were after is the level above.
    await user.keyboard("{Escape}")
    expect(
      await screen.findByRole("link", { name: "API keys" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Close navigation" }),
    ).toHaveAttribute("aria-expanded", "true")

    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).toHaveAttribute("aria-expanded", "false")
  })

  describe("Settings on a phone, from each rail", () => {
    const openMenu = async (user: ReturnType<typeof userEvent.setup>) => {
      await user.click(screen.getByRole("button", { name: "Open navigation" }))
      await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    }

    it.each([
      ["/organization/members", { operator: false }],
      ["/settings", { operator: true }],
    ] as const)(
      "navigates rather than opening a level from %s",
      async (url, options) => {
        mockMatchMedia(true)
        const user = userEvent.setup()
        await renderShell(bootstrap(), { url, ...options })

        await openMenu(user)
        // A link, not the level's button: the settings rail is already showing.
        expect(screen.queryByRole("button", { name: "Settings" })).toBeNull()
        const row = await screen.findByRole("link", { name: "Settings" })
        expect(row).toHaveAttribute("href", url)
        await user.click(row)

        const toggle = screen.getByRole("button", { name: "Open navigation" })
        expect(toggle).toHaveAttribute("aria-expanded", "false")
        expect(toggle).toHaveFocus()
      },
    )
  })

  it("reopens the drawer on the workspace menu, not on the level it was left in", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await openSettingsLevel(user)
    await user.click(screen.getByRole("button", { name: "Close navigation" }))
    await user.click(screen.getByRole("button", { name: "Open navigation" }))

    // The submenu belongs to the drawer that framed it. Surviving the close
    // would show the organization's rows to someone reopening the menu from a
    // workspace page, with no tap of theirs to explain it.
    expect(
      await screen.findByRole("link", { name: "API keys" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Members & roles" })).toBeNull()
  })

  it("offers Create workspace to a role the server would let create one", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    await user.click(
      await screen.findByRole("button", { name: /^Switch workspace/ }),
    )
    const menu = await screen.findByRole("dialog")
    // Awaited, not assumed: the row is gated on `canManage(context.data)`, so it
    // arrives with the membership context rather than with the menu.
    expect(
      await within(menu).findByRole("button", { name: "Create workspace" }),
    ).toBeInTheDocument()
  })

  it("withholds Create workspace from a role the server would refuse", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    // `POST /api/v1/workspaces` is owners and admins only, and the Workspaces page
    // gates its own create control on the same predicate. Offering it here would
    // hand a member the whole form and report the refusal as a 403 after they
    // had typed a name.
    await renderShell(bootstrap(), { context: { role: "member" } })

    await user.click(
      await screen.findByRole("button", { name: /^Switch workspace/ }),
    )
    const menu = await screen.findByRole("dialog")
    // The organization row first, and awaited: it is what says the membership
    // context landed, so the absence below is a refused row rather than a row
    // whose answer had not arrived yet. Both come from that one read.
    expect(
      await within(menu).findByText("Default Organization"),
    ).toBeInTheDocument()
    expect(
      within(menu).queryByRole("button", { name: "Create workspace" }),
    ).toBeNull()
  })

  it("leaves the organization rail by its own way back", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/organization/members" })

    // The organization rail has no switcher; it has the one link back to where
    // the shell opened.
    expect(await screen.findByText(/^Back to /)).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Switch workspace" }),
    ).toBeNull()
  })

  it("returns you to where you were on each rail rather than to its landing", async () => {
    mockMatchMedia(false)
    // The design's A ⇄ B note: crossing a rail should resume it, not reset it.
    // Seeded through the memory rather than by navigating twice, because the
    // controls under test are what read it.
    window.localStorage.setItem(
      "otari.dashboard.lastOrganizationLocation",
      "/budgets",
    )
    const user = userEvent.setup()
    await renderShell()

    await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    expect(
      await screen.findByRole("link", { name: "Settings" }),
    ).toHaveAttribute("href", "/budgets")
  })

  it("lands on Account when there is nothing to resume", async () => {
    mockMatchMedia(false)
    // The solo-operator path: nothing remembered, so the way in must still be one
    // click to somewhere useful rather than a dead control.
    const user = userEvent.setup()
    await renderShell()

    await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    expect(
      await screen.findByRole("link", { name: "Settings" }),
    ).toHaveAttribute("href", "/account")
  })

  it("does not resume onto a destination this deployment gates off", async () => {
    mockMatchMedia(false)
    // Registered and still an organization destination, so the registry check
    // passes it; the gateway was restarted against a config that no longer
    // reports the surface. The only way onto that rail must not land on the
    // "not available here" panel.
    window.localStorage.setItem(
      "otari.dashboard.lastOrganizationLocation",
      "/settings",
    )
    const user = userEvent.setup()
    await renderShell(bootstrap({ surfaces: ["organizations", "budgets"] }))

    await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    expect(
      await screen.findByRole("link", { name: "Settings" }),
    ).toHaveAttribute("href", "/account")
  })

  it("does not record a gated-off route it answered with the panel", async () => {
    mockMatchMedia(false)
    // Reached by URL, refused by the shell. Recording it would make the panel
    // the page the rail resumes to.
    await renderShell(bootstrap({ surfaces: ["organizations"] }), {
      url: "/settings",
    })
    await screen.findByText("Gateway is not available here")

    expect(
      window.localStorage.getItem("otari.dashboard.lastOrganizationLocation"),
    ).toBeNull()
  })

  it("expands a nav group to reveal its nested destinations", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    // Providers on the organization rail is the group a rail still has.
    await renderShell(bootstrap(), { url: "/organization/members" })
    await screen.findByRole("button", { name: "Providers" })
    const sidebar = screen.getByRole("region", { name: "Organization" })

    // Shut to start. The panel stays mounted so it has a height to animate from,
    // but it is `hidden` and `aria-hidden` while shut, so its rows are reachable
    // by neither tab nor a screen reader until the group opens.
    expect(
      within(sidebar).queryByRole("link", { name: "Web search" }),
    ).toBeNull()
    expect(
      within(sidebar).getByText("Web search").closest("[hidden]"),
    ).not.toBeNull()

    await user.click(within(sidebar).getByRole("button", { name: "Providers" }))
    expect(
      within(sidebar).getByRole("link", { name: "Web search" }),
    ).toBeInTheDocument()
    expect(
      within(sidebar).getByRole("link", { name: "Inference" }),
    ).toBeInTheDocument()
  })

  it("opens the group that holds the current route, without a click", async () => {
    mockMatchMedia(false)
    // Arriving by bookmark or shared URL should show where you are rather than
    // a shut group that hides it.
    await renderShell(bootstrap(), { url: "/organization/web-search-keys" })

    expect(
      await screen.findByRole("button", { name: "Providers", expanded: true }),
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Web search" })).toBeInTheDocument()
  })

  it("signs out from the account menu rather than the page header", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    // The header carried this until the sidebar grew an account block.
    expect(screen.queryByRole("button", { name: "Log out" })).toBeNull()
    await user.click(screen.getByRole("button", { name: /^Account:/ }))
    expect(
      await screen.findByRole("button", { name: "Log out" }),
    ).toBeInTheDocument()
  })

  it("keeps the documentation reachable from the account menu, for the phone", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    // The top bar's cluster is `hidden md:flex`, and this menu is what the
    // mobile drawer contains, so without this row the docs have no control
    // pointing at it below the breakpoint. The row carries `md:hidden` for the
    // mirror-image reason: above it, the top bar already answers.
    await user.click(screen.getByRole("button", { name: /^Account:/ }))
    const guideRow = await screen.findByRole("link", { name: "Docs" })
    expect(guideRow).toHaveAttribute("href", "https://docs.otari.ai/")
    expect(guideRow).toHaveClass("md:hidden")
  })

  it("titles a nested destination after itself, not after its group", async () => {
    mockMatchMedia(false)
    // `navItemForPath` answers with the entry that gates a path, which for a
    // child is its parent; the title wants the leaf.
    await renderShell(bootstrap(), { url: "/organization/web-search-keys" })

    await waitFor(() => expect(document.title).toBe("Web search · Otari"))
  })

  it("keeps Deployment shut until its heading is opened", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/members" })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    const heading = await within(sidebar).findByRole("button", {
      name: "Deployment",
    })
    expect(heading).toHaveAttribute("aria-expanded", "false")
    expect(within(sidebar).queryByRole("link", { name: "Accounts" })).toBeNull()

    await user.click(heading)

    expect(heading).toHaveAttribute("aria-expanded", "true")
    expect(
      within(sidebar).getByRole("link", { name: "Gateway" }),
    ).toBeInTheDocument()
  })

  it("opens Deployment on one of its own pages, with that row current", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/settings" })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })

    expect(
      await within(sidebar).findByRole("link", { name: "Gateway" }),
    ).toHaveAttribute("aria-current", "page")
    expect(
      within(sidebar).getByRole("button", { name: "Deployment" }),
    ).toHaveAttribute("aria-expanded", "true")
    expect(within(sidebar).queryByRole("link", { name: "Activity" })).toBeNull()
  })

  it("offers Deployment from an icon on the collapsed rail", async () => {
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/members" })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })

    await user.click(
      await within(sidebar).findByRole("button", { name: "Deployment" }),
    )

    expect(
      within(sidebar).getByRole("link", { name: "Accounts" }),
    ).toBeInTheDocument()
  })

  it("offers no Deployment group to a caller who operates nothing there", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/organization/members",
      operator: false,
    })

    await screen.findByRole("link", { name: "Members & roles" })
    expect(screen.queryByRole("button", { name: "Deployment" })).toBeNull()
  })

  it("reaches a group's nested destinations from the collapsed rail", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    // Collapsed, a group is a flyout rather than a link to its own page, so
    // each of its rows keeps an affordance.
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    await renderShell(bootstrap(), { url: "/organization/members" })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    await within(sidebar).findByRole("button", { name: "Providers" })

    expect(
      within(sidebar).queryByRole("link", { name: "Providers" }),
    ).toBeNull()
    await user.click(within(sidebar).getByRole("button", { name: "Providers" }))

    expect(
      await screen.findByRole("link", { name: "Web search" }),
    ).toHaveAttribute("href", "/organization/web-search-keys")
    expect(screen.getByRole("link", { name: "Inference" })).toHaveAttribute(
      "href",
      "/organization/provider-keys",
    )
  })

  it("marks one link as the current page on a nested route", async () => {
    mockMatchMedia(false)
    // TanStack's Link matches a prefix by default, so /organization/members
    // would leave `aria-current` on the organization's General too. That attribute is the
    // half of the selected state a screen reader reads.
    await renderShell(bootstrap(), { url: "/organization/members" })

    await screen.findByRole("link", { name: "Members & roles" })
    const current = screen
      .getAllByRole("link")
      .filter((link) => link.getAttribute("aria-current") === "page")
      .map((link) => link.textContent)
    expect(current).toEqual(["Members & roles"])
  })
})

describe("the telemetry the sidebar records", () => {
  beforeEach(() => {
    resetTelemetrySpy()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("records a move to another destination", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization" })

    await user.click(await screen.findByRole("link", { name: "Guardrails" }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "guardrails",
      context: "organization_settings",
    })
  })

  it("names the rail the destination belongs to, not the one on screen", async () => {
    // The organization rail is a context switch rather than a section, and the
    // row that crosses into it is on the workspace rail. Reading the context
    // from the destination is what puts that move on the rail it landed on.
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/members" })

    await user.click(await screen.findByRole("button", { name: "Providers" }))
    await user.click(await screen.findByRole("link", { name: "Inference" }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "provider-keys",
      context: "organization_settings",
    })
  })

  it("keeps reporting the Traces row as sessions", async () => {
    // Reports filtered on tab_name "sessions" would otherwise drop to zero.
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/models" })

    await user.click(await screen.findByRole("link", { name: "Traces" }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "sessions",
      context: "workspace_sidebar",
    })
  })

  it("does not record a click on the row you are already on", async () => {
    // Counting those would inflate whichever page people sit on longest.
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/guardrails" })

    await user.click(await screen.findByRole("link", { name: "Guardrails" }))

    expect(recordEvent).not.toHaveBeenCalled()
  })

  it("names the index rather than reporting it as an empty string", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/models" })

    await user.click(screen.getByRole("link", { name: "Activity" }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "index",
      context: "workspace_sidebar",
    })
  })

  it("records a deployment page under its own context, not the workspace one", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/settings", operator: true })

    const rail = screen.getByRole("navigation", { name: "Sidebar" })
    await user.click(
      await within(rail).findByRole("link", { name: "Accounts" }),
    )

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "accounts",
      context: "deployment_settings",
    })
  })

  it("records returning to an organization page from the account menu", async () => {
    mockMatchMedia(false)
    window.localStorage.setItem(
      "otari.dashboard.lastSettingsLocation",
      "/organization/members",
    )
    const user = userEvent.setup()
    await renderShell()

    await screen.findByRole("link", { name: "API keys" })
    await enterSettings(user)

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "members",
      context: "organization_settings",
    })
  })

  it("records returning to a deployment page from the account menu", async () => {
    mockMatchMedia(false)
    window.localStorage.setItem(
      "otari.dashboard.lastSettingsLocation",
      "/admin/accounts",
    )
    const user = userEvent.setup()
    await renderShell()

    await screen.findByRole("link", { name: "API keys" })
    await enterSettings(user)

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "accounts",
      context: "deployment_settings",
    })
  })

  it("records leaving it by the way back", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/members" })

    await user.click(await screen.findByRole("link", { name: /^Back to/ }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.TAB_CHANGED, {
      tab_name: "index",
      context: "workspace_sidebar",
    })
  })
})

type Role = "owner" | "admin" | "member" | "viewer"

/** A caller of `role` in the Platform workspace who operates nothing. */
function asRole(role: Role) {
  return {
    operator: false,
    context: {
      role,
      workspace_memberships: [
        { workspace_id: "ws-platform", name: "Platform", role },
      ],
    },
  }
}

/** Every link in the rail, by href, a group's hidden rows included. */
function railLinks(): string[] {
  return within(screen.getByRole("navigation", { name: "Sidebar" }))
    .getAllByRole("link", { hidden: true })
    .map((link) => link.getAttribute("href") ?? "")
}

const WORKSPACE_RAIL = [
  "/",
  "/traces",
  "/people",
  "/guardrails",
  "/routing",
  "/models",
  "/tools",
  "/mcp-servers",
  "/keys",
]

describe("the workspace rail, per role", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  for (const role of ["owner", "admin", "member", "viewer"] as const) {
    it(`gives a ${role} the same workspace rail`, async () => {
      mockMatchMedia(false)
      await renderShell(bootstrap(), asRole(role))
      await screen.findByRole("link", { name: "API keys" })
      expect(railLinks()).toEqual(WORKSPACE_RAIL)
    })
  }

  it("selects Guardrails on one guardrail's page", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/guardrails/some-guardrail",
      ...asRole("owner"),
    })
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    const guardrails = await within(sidebar).findByRole("link", {
      name: "Guardrails",
    })
    expect(guardrails).toHaveAttribute("aria-current", "page")
    expect(guardrails.className).toBe(
      `${navRowClass({ isActive: true, isCollapsed: false })} w-full`,
    )
    const tools = within(sidebar).getByRole("link", { name: "Tools" })
    expect(tools).not.toHaveAttribute("aria-current")
    expect(tools.className).toBe(
      `${navRowClass({ isActive: false, isCollapsed: false })} w-full`,
    )
  })

  for (const [path, row] of [
    ["/routing", "Routing"],
    ["/routing/coding", "Routing"],
    ["/requests", "Traces"],
    ["/tools/web-search", "Tools"],
  ] as const) {
    it(`announces ${row} as the current row on ${path}, and no other`, async () => {
      mockMatchMedia(false)
      await renderShell(bootstrap(), { url: path, ...asRole("member") })
      const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
      expect(
        await within(sidebar).findByRole("link", { name: row }),
      ).toHaveAttribute("aria-current", "page")
      expect(
        within(sidebar)
          .getAllByRole("link")
          .filter((link) => link.getAttribute("aria-current") === "page"),
      ).toHaveLength(1)
    })
  }
})

/** The openings so far; the shell's page views share the same recorder. */
function openings() {
  return recordEvent.mock.calls.filter(
    ([event]) => event === TELEMETRY_EVENTS.CREATE_API_KEY_OPENED,
  )
}

describe("the rail's Create API key", () => {
  // The dialog is its own lazy chunk. Its first import compiles a large module
  // graph, which on a loaded runner outlasts `findByRole`'s one second, so it
  // is loaded before any test opens it.
  beforeAll(async () => {
    await import("@/features/keys/CreateKeyDialog")
  })

  beforeEach(() => {
    resetTelemetrySpy()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it("is named on hover when the rail is collapsed", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), asRole("owner"))
    await user.click(
      await screen.findByRole("button", { name: "Collapse sidebar" }),
    )
    const create = await screen.findByRole("button", { name: "Create API key" })
    expect(create).not.toHaveTextContent("Create API key")
    await user.hover(create)
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "Create API key",
    )
  })

  it("is 44px on touch like the rail's rows", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), asRole("owner"))
    const create = await screen.findByRole("button", { name: "Create API key" })
    expect(create).toHaveClass("pointer-coarse:min-h-11")
  })

  it("records that the dialog was opened from the sidebar, once per opening", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), asRole("member"))
    await user.click(
      await screen.findByRole("button", { name: "Create API key" }),
    )
    const dialog = await screen.findByRole("dialog", { name: "Create API key" })
    expect(openings()).toEqual([
      [TELEMETRY_EVENTS.CREATE_API_KEY_OPENED, { entry_point: "sidebar" }],
    ])
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }))
    await user.click(
      await screen.findByRole("button", { name: "Create API key" }),
    )
    await waitFor(() => expect(openings()).toHaveLength(2))
  })

  // Twice: after its first open the dialog stays mounted, and takes focus
  // before the drawer has closed around the button that opened it.
  it("hands focus back to the drawer's toggle on a phone", async () => {
    // A browser refuses focus inside an `inert` subtree, the closed drawer
    // included; jsdom does not.
    const focus = HTMLElement.prototype.focus
    vi.spyOn(HTMLElement.prototype, "focus").mockImplementation(function (
      this: HTMLElement,
      options?: FocusOptions,
    ) {
      if (!this.closest("[inert]")) focus.call(this, options)
    })
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell(bootstrap(), asRole("owner"))
    for (const _ of [1, 2]) {
      await user.click(screen.getByRole("button", { name: "Open navigation" }))
      await user.click(
        await screen.findByRole("button", { name: "Create API key" }),
      )
      const dialog = await screen.findByRole("dialog", {
        name: "Create API key",
      })
      await user.click(within(dialog).getByRole("button", { name: "Cancel" }))
      await waitFor(() =>
        expect(
          screen.getByRole("button", { name: "Open navigation" }),
        ).toHaveFocus(),
      )
    }
  })

  it("names the drawer's toggle only for an opening from the drawer", async () => {
    // An opener that is gone by the time the dialog closes, as the key-created
    // step leaves it: focus then goes to whatever target the opening named.
    function PageOpener() {
      const openCreateKey = useOpenCreateKey()
      const [isShown, setShown] = useState(true)
      return isShown ? (
        <button
          type="button"
          onClick={() => {
            openCreateKey("api_keys_page")
            setShown(false)
          }}
        >
          New key here
        </button>
      ) : null
    }
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      ...asRole("owner"),
      page: <PageOpener />,
    })
    await user.click(screen.getByRole("button", { name: "New key here" }))
    const dialog = await screen.findByRole("dialog", { name: "Create API key" })
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }))
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "Create API key" }),
      ).toBeNull(),
    )
    // A frame for the dialog's own restore to have run.
    await new Promise((resolve) => requestAnimationFrame(resolve))
    expect(
      screen.getByRole("button", { name: "Open navigation" }),
    ).not.toHaveFocus()
  })

  it("is not offered to a viewer, who is refused a key", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), asRole("viewer"))
    // A rail row first: it arrives with the caller's role, so the absence
    // below is a refusal rather than an answer still coming.
    await screen.findByRole("link", { name: "API keys" })
    expect(screen.queryByRole("button", { name: "Create API key" })).toBeNull()
  })

  it("leads the workspace rail only", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/organization/members",
      ...asRole("owner"),
    })
    await screen.findByRole("link", { name: "Members & roles" })
    expect(screen.queryByRole("button", { name: "Create API key" })).toBeNull()
  })
})

describe("the team budget at the rail's foot", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  // A period still running, so the spend it reports is this period's.
  const LIMIT = [
    organizationSpendCeiling({
      max_budget: 250,
      current_spend: 50,
      period_end: "2999-01-01T00:00:00Z",
    }),
  ]

  it("links a manager's team budget to Spend & budgets", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/keys",
      spendCeilings: LIMIT,
      ...asRole("owner"),
    })
    const budget = await screen.findByRole("link", { name: /Team budget/ })
    expect(budget).toHaveAttribute("href", "/budgets")
    expect(budget).toHaveTextContent("20%")
  })

  it("leaves it out of the collapsed rail", async () => {
    mockMatchMedia(false)
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    await renderShell(bootstrap(), {
      url: "/keys",
      spendCeilings: LIMIT,
      ...asRole("owner"),
    })
    await screen.findByRole("link", { name: "API keys" })
    expect(screen.queryByText("Team budget")).toBeNull()
    // And it is the collapse that withholds it.
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Expand sidebar" }))
    expect(
      await screen.findByRole("link", { name: /Team budget/ }),
    ).toBeInTheDocument()
  })

  it("shows a member nothing, whatever the limit", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/keys",
      spendCeilings: LIMIT,
      ...asRole("member"),
    })
    await screen.findByRole("link", { name: "API keys" })
    expect(screen.queryByText("Team budget")).toBeNull()
  })
})

describe("the rail's density", () => {
  beforeEach(() => {
    resetTelemetrySpy()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  const railRow = (name: string) => {
    const sidebar = screen.getByRole("navigation", { name: "Sidebar" })
    return within(sidebar).findByRole("link", { name })
  }

  it("is a 240px rail of 32px rows", async () => {
    mockMatchMedia(false)
    const { container } = await renderShell()

    expect(container.querySelector("aside")).toHaveClass("w-[15rem]")
    const row = await railRow("People")
    expect(row.className).toBe(`${navRowClass({ isCollapsed: false })} w-full`)
    expect(row).toHaveClass("min-h-8", "pointer-coarse:min-h-11")
  })

  it("does not read the retired switch's stored value", async () => {
    // A value the retired density switch left in storage must not change the
    // rail's width.
    window.localStorage.setItem("otari.dashboard.sidebarDense", "0")
    mockMatchMedia(false)
    const { container } = await renderShell()

    expect(container.querySelector("aside")).toHaveClass("w-[15rem]")
    expect(await railRow("People")).toHaveClass("min-h-8")
  })

  it("makes Create API key 32px", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), asRole("owner"))

    expect(
      await screen.findByRole("button", { name: "Create API key" }),
    ).toHaveClass("button--sm")
  })

  it("gives the collapsed rail and the mobile drawer the same row", async () => {
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    mockMatchMedia(false)
    const collapsed = await renderShell()
    expect(collapsed.container.querySelector("aside")).toHaveClass("w-[4.5rem]")
    expect((await railRow("People")).className).toBe(
      `${navRowClass({ isCollapsed: true })} w-full`,
    )
    collapsed.unmount()
    cleanup()
    window.localStorage.removeItem("otari.dashboard.sidebarCollapsed")

    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()
    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    expect((await railRow("People")).className).toBe(
      `${navRowClass({ isCollapsed: false })} w-full`,
    )
    expect(await railRow("People")).toHaveClass("pointer-coarse:min-h-11")
  })

  it("offers no density switch in the account menu", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell()

    await user.click(await screen.findByRole("button", { name: /^Account:/ }))
    await screen.findByRole("dialog", { name: "Account" })
    expect(screen.queryByRole("switch")).toBeNull()
    expect(screen.queryByText(/dense/i)).toBeNull()
  })
})

const ACCOUNT_LINKS = ["/account"]
const WORKSPACE_LINKS = [
  "/workspaces/ws-platform",
  "/workspaces/ws-platform?tab=providers",
]
const ORGANIZATION_LINKS = [
  "/workspaces",
  "/organization/members",
  "/organization/domains",
  "/organization/sso",
  "/budgets",
  "/organization/provider-keys",
  "/organization/web-search-keys",
  "/organization/provider-access",
  "/organization/mcp-servers",
  "/organization/guardrails",
  "/organization",
]

/** A member of the organization who administers the Platform workspace. */
const WORKSPACE_ADMIN = {
  operator: false,
  context: {
    role: "member" as const,
    workspace_memberships: [
      { workspace_id: "ws-platform", name: "Platform", role: "admin" as const },
    ],
  },
}

describe("the settings rail", () => {
  beforeEach(() => {
    resetTelemetrySpy()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  it.each([
    ["member", asRole("member"), ACCOUNT_LINKS],
    ["viewer", asRole("viewer"), ACCOUNT_LINKS],
    [
      "workspace admin",
      WORKSPACE_ADMIN,
      [...ACCOUNT_LINKS, ...WORKSPACE_LINKS],
    ],
    [
      "organization admin",
      asRole("admin"),
      [...ACCOUNT_LINKS, ...WORKSPACE_LINKS, ...ORGANIZATION_LINKS],
    ],
  ])("shows a %s their groups", async (_role, caller, links) => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), caller)
    await screen.findByRole("link", { name: "API keys" })

    await enterSettings(user)

    await screen.findByText("ACCOUNT PAGE")
    expect(railLinks()).toEqual(links)
    expect(screen.queryByRole("button", { name: "Deployment" })).toBeNull()
  })

  it("adds Deployment for an operator", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/account" })
    expect(
      await screen.findByRole("button", { name: "Deployment" }),
    ).toBeInTheDocument()
  })

  it("names the selected workspace beside the Workspace heading", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/account", ...WORKSPACE_ADMIN })

    await screen.findByRole("region", { name: "Workspace" })
    expect(group("Workspace").getByText("Platform")).toHaveClass("truncate")
    expect(group("Workspace").getByText("Workspace")).toHaveClass(
      "whitespace-nowrap",
    )
  })

  it.each([
    [
      "General",
      "/workspaces/ws-platform",
      "/workspaces/ws-platform?tab=general",
    ],
    [
      "Model & provider access",
      "/workspaces/ws-platform?tab=providers",
      "/workspaces/ws-platform?tab=providers",
    ],
  ])(
    "takes a workspace admin to %s and lands there again",
    async (row, href, landing) => {
      mockMatchMedia(false)
      const user = userEvent.setup()
      await renderShell(bootstrap(), { url: "/account", ...WORKSPACE_ADMIN })

      const link = await screen.findByRole("link", { name: row })
      expect(link).toHaveAttribute("href", href)
      await user.click(link)

      await waitFor(() =>
        expect(screen.getByRole("link", { name: row })).toHaveAttribute(
          "aria-current",
          "page",
        ),
      )
      expect(
        screen
          .getAllByRole("link")
          .filter((one) => one.getAttribute("aria-current") === "page"),
      ).toHaveLength(1)
      expect(recordEvent).not.toHaveBeenCalled()
      await user.click(screen.getByRole("button", { name: /^Account:/ }))
      expect(
        await screen.findByRole("link", { name: "Settings" }),
      ).toHaveAttribute("href", landing)
    },
  )

  it("highlights Workspaces on another workspace's page", async () => {
    mockMatchMedia(false)
    await renderShell(bootstrap(), {
      url: "/workspaces/ws-other",
      ...asRole("owner"),
    })

    await screen.findByRole("region", { name: "Workspace" })
    expect(
      group("Organization").getByRole("link", { name: "Workspaces" }),
    ).toHaveAttribute("aria-current", "page")
    expect(
      group("Workspace").getByRole("link", { name: "General" }),
    ).not.toHaveAttribute("aria-current")
  })

  it("forgets a workspace page the caller can no longer manage", async () => {
    mockMatchMedia(false)
    window.localStorage.setItem(
      "otari.dashboard.lastSettingsLocation",
      "/workspaces/ws-platform?tab=providers",
    )
    const user = userEvent.setup()
    await renderShell(bootstrap(), asRole("member"))
    await screen.findByRole("link", { name: "API keys" })

    await user.click(screen.getByRole("button", { name: /^Account:/ }))

    expect(
      await screen.findByRole("link", { name: "Settings" }),
    ).toHaveAttribute("href", "/account")
  })

  it.each([
    ["/Workspaces/ws-platform", "General"],
    ["/Organization/Members", "Members & roles"],
    ["/Account/", "Account settings"],
  ])("draws itself on %s, which the router serves", async (url, row) => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      ...asRole("admin"),
      page: <Link to={url as "/account"}>ODD ADDRESS</Link>,
    })
    await user.click(await screen.findByRole("link", { name: "ODD ADDRESS" }))

    await screen.findByRole("region", { name: "Workspace" })
    expect(
      screen
        .getAllByRole("link")
        .filter((one) => one.getAttribute("aria-current") === "page")
        .map((one) => one.textContent),
    ).toEqual([row])
  })

  it("names the two General and two access rows apart when the rail is collapsed", async () => {
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    mockMatchMedia(false)
    await renderShell(bootstrap(), { url: "/account", ...asRole("admin") })

    await screen.findByRole("link", { name: "Workspace: General" })
    for (const name of [
      "Workspace: General",
      "Workspace: Model & provider access",
      "Organization: General",
      "Organization: Model & provider access",
    ]) {
      expect(screen.getByRole("link", { name })).toHaveAttribute("title", name)
    }
  })

  it("is still offered when the rail is collapsed", async () => {
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    mockMatchMedia(false)
    const user = userEvent.setup()
    const { container } = await renderShell()
    expect(container.querySelector("aside")).toHaveClass("w-[4.5rem]")

    await enterSettings(user)

    expect(
      await screen.findByRole("link", { name: "Members & roles" }),
    ).toBeInTheDocument()
  })

  it("on a phone opens as a level inside the drawer, and Back returns focus to the account control", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell(bootstrap(), asRole("member"))

    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await screen.findByRole("link", { name: "API keys" })
    await openSettingsLevel(user)

    expect(
      await screen.findByRole("link", { name: "Account settings" }),
    ).toBeInTheDocument()
    expect(screen.getByText("PAGE CONTENT")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /^Back to / })).toHaveFocus()

    await user.click(screen.getByRole("button", { name: /^Back to / }))
    expect(screen.getByRole("button", { name: /^Account:/ })).toHaveFocus()
  })
})

describe("AppShell settings search", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    window.localStorage.clear()
  })

  const field = () =>
    screen.findByRole("combobox", { name: "Search all settings" })
  const groups = () =>
    screen.queryByRole("navigation", { name: "Sidebar" }) !== null

  it("takes / on a settings page, and Enter opens the first result", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/settings" })
    await screen.findByRole("link", { name: "Members & roles" })

    await user.keyboard("/")
    expect(await field()).toHaveFocus()

    await user.keyboard("members")
    expect(groups()).toBe(false)
    expect(
      screen.getByRole("option", { name: /^Members & roles/ }),
    ).toHaveAttribute("aria-selected", "true")

    await user.keyboard("{Enter}")
    expect(await screen.findByText("MEMBERS PAGE")).toBeInTheDocument()
    expect(await field()).toHaveValue("")
    expect(groups()).toBe(true)
    expect(screen.getByRole("main")).toHaveFocus()
  })

  it("reaches a page of the shut Deployment group", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/organization/members" })
    await screen.findByRole("button", { name: "Deployment" })

    await user.type(await field(), "blocked emails")
    const result = screen.getByRole("option", { name: /^Blocked emails/ })
    expect(result).toHaveAttribute("href", "/admin/accounts")
  })

  it.each([
    ["desktop", false],
    ["phone", true],
  ])("outlines a clicked setting on its page, on a %s", async (_, isPhone) => {
    mockMatchMedia(isPhone)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      url: "/account",
      page: <h2>Dashboard password</h2>,
    })
    if (isPhone)
      await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await user.type(await field(), "password")
    await user.click(
      screen.getByRole("option", { name: /^Dashboard password/ }),
    )
    await waitFor(() =>
      expect(document.querySelector("[data-found]")).toHaveTextContent(
        "Dashboard password",
      ),
    )
    expect(
      isPhone
        ? screen.getByRole("button", { name: "Open navigation" })
        : screen.getByRole("main"),
    ).toHaveFocus()
  })

  it("finds the running gateway's config, and says how many it found", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      url: "/organization/members",
      settings: {
        ...SETTINGS_WITH_PRICING,
        config: [
          {
            key: "forwarded_allow_ips",
            description: "Proxies uvicorn trusts",
          } as GatewaySettings["config"][number],
        ],
      },
    })
    await screen.findByRole("button", { name: "Deployment" })
    await user.type(await field(), "uvicorn")
    expect(
      await screen.findByRole("option", { name: /^forwarded_allow_ips/ }),
    ).toHaveAttribute("aria-selected", "true")
    expect(screen.getByText("1 result")).toBeInTheDocument()
  })

  it("moves the choice with the arrows, around the ends", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/settings" })
    await screen.findByRole("link", { name: "Members & roles" })

    await user.type(await field(), "web search")
    const options = screen.getAllByRole("option")
    expect(options.length).toBeGreaterThan(1)
    expect(screen.getByText(`${options.length} results`)).toBeInTheDocument()

    await user.keyboard("{ArrowUp}")
    const last = screen.getAllByRole("option").at(-1)
    expect(last).toHaveAttribute("aria-selected", "true")
    expect(await field()).toHaveAttribute("aria-activedescendant", last?.id)

    await user.keyboard("{ArrowDown}")
    expect(screen.getAllByRole("option")[0]).toHaveAttribute(
      "aria-selected",
      "true",
    )
  })

  it("finds no operator page for someone who operates nothing", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      url: "/organization/members",
      operator: false,
    })
    await screen.findByRole("link", { name: "Members & roles" })

    await user.type(await field(), "blocked emails")
    expect(screen.queryByRole("option")).toBeNull()
    expect(screen.getByText("No settings found")).toBeInTheDocument()

    await user.keyboard("{Escape}")
    expect(await field()).toHaveValue("")
    expect(groups()).toBe(true)
  })

  it("leaves / alone in a dialog", async () => {
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), {
      url: "/settings",
      page: (
        <div role="dialog" aria-label="Edit">
          <button type="button">Inside</button>
        </div>
      ),
    })
    await field()
    await user.click(screen.getByRole("button", { name: "Inside" }))
    await user.keyboard("/")
    expect(screen.getByRole("button", { name: "Inside" })).toHaveFocus()
  })

  it("is not on the workspace rail", async () => {
    mockMatchMedia(false)
    await renderShell()
    await screen.findByRole("link", { name: "API keys" })
    expect(
      screen.queryByRole("combobox", { name: "Search all settings" }),
    ).toBeNull()
  })

  it("opens a collapsed rail from its icon and takes focus", async () => {
    window.localStorage.setItem("otari.dashboard.sidebarCollapsed", "1")
    mockMatchMedia(false)
    const user = userEvent.setup()
    await renderShell(bootstrap(), { url: "/settings" })

    await user.click(
      await screen.findByRole("button", { name: "Search all settings" }),
    )
    expect(await field()).toHaveFocus()
  })

  it("on a phone clears on Escape before the drawer closes a level", async () => {
    mockMatchMedia(true)
    const user = userEvent.setup()
    await renderShell()
    await user.click(screen.getByRole("button", { name: "Open navigation" }))
    await screen.findByRole("link", { name: "API keys" })
    await openSettingsLevel(user)

    await user.type(await field(), "memb")
    await user.keyboard("{Escape}")
    expect(await field()).toHaveValue("")

    await user.keyboard("{Escape}")
    expect(await screen.findByRole("link", { name: "API keys" })).toBeVisible()
  })
})
