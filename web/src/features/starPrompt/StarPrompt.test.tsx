import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { OrganizationContext } from "@/client"
import {
  markFirstRunShown,
  resetFirstRunShown,
} from "@/features/firstRun/shownThisLoad"
import { StarPrompt } from "@/features/starPrompt/StarPrompt"
import { resetNavOverflow } from "@/features/starPrompt/shellWaits"
import { readStoredStarPrompt } from "@/features/starPrompt/storage"
import { API_ROOT, apiFetch } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"

const WORKSPACE = "44444444-4444-4444-4444-444444444444"
const IDLE_MS = 5_000
const HOLD_MS = 350
const MOMENT_MS = 450

const operatorContext = (overrides: Partial<OrganizationContext> = {}) =>
  organizationContext({
    workspace_memberships: [
      { workspace_id: WORKSPACE, name: "Default Workspace", role: "owner" },
    ],
    ...overrides,
  })

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

/**
 * Serves the organization context and the caller's own request count.
 * `goDown` turns every later request into a network fault, and the liveness
 * probe into a timeout, which is what confirms the gateway is down.
 */
function mockApi(
  options: {
    count?: number
    countFails?: boolean
    countMissing?: boolean
  } = {},
) {
  const state = {
    down: false,
    count: options.count ?? 5,
    countFails: options.countFails ?? false,
    countMissing: options.countMissing ?? false,
  }
  const fetchMock = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input) => {
      const url = String(input)
      if (state.down) {
        if (url.includes("/health/liveness")) {
          throw new DOMException("The operation timed out.", "TimeoutError")
        }
        if (url.includes("/probe")) throw new Error("network down")
      }
      if (url.includes(`${API_ROOT}/organizations/me/usage?`)) {
        if (state.countFails) {
          return jsonResponse({ detail: "boom" }, 500)
        }
        const limit = Number(
          new URLSearchParams(url.split("?")[1]).get("limit"),
        )
        return state.countMissing
          ? jsonResponse({})
          : jsonResponse(
              Array.from({ length: Math.min(state.count, limit) }, () => ({})),
            )
      }
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse(operatorContext())
      }
      return jsonResponse({ data: [], count: 0 })
    })
  return { fetchMock, goDown: () => (state.down = true) }
}

/** A request the test can make fail, to drive the gateway-down wait. */
function FailingProbe() {
  const [enabled, setEnabled] = useState(false)
  useQuery({
    queryKey: ["star-prompt-probe"],
    queryFn: () => apiFetch("/probe"),
    enabled,
    retry: false,
  })
  return (
    <button type="button" onClick={() => setEnabled(true)}>
      fail
    </button>
  )
}

function mediaQueryList(query: string, matches: boolean) {
  return {
    matches,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => true,
  }
}

interface HarnessOptions {
  mode?: "docked" | "floating"
  isCollapsed?: boolean
  isActivityRoute?: boolean
  bandsHeight?: number
  count?: number
  countFails?: boolean
  countMissing?: boolean
  reducedMotion?: boolean
}

function renderPrompt(options: HarnessOptions = {}) {
  const api = mockApi(options)
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const view = render(
    <QueryClientProvider client={client}>
      <DeploymentProvider value={bootstrap()}>
        <SelectedWorkspaceProvider>
          {options.bandsHeight === undefined ? null : (
            <div data-slot="shell-bands" data-h={options.bandsHeight} />
          )}
          <nav aria-label="Sidebar">
            <a href="/" aria-current="page">
              Activity
            </a>
          </nav>
          <main id="main-content" tabIndex={-1} />
          <FailingProbe />
          <StarPrompt
            mode={options.mode ?? "docked"}
            isCollapsed={options.isCollapsed}
            isActivityRoute={options.isActivityRoute}
          />
        </SelectedWorkspaceProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
  )
  return { ...view, ...api }
}

const panel = () =>
  screen.queryByRole("region", { name: "Star Otari on GitHub" })

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

async function flush() {
  await advance(0)
}

/** Renders, lets the reads settle, then waits out the quiet period. */
async function renderAndIdle(options: HarnessOptions = {}) {
  const view = renderPrompt(options)
  await flush()
  await advance(IDLE_MS)
  return view
}

function stubAnimations() {
  const calls: {
    frames: Keyframe[]
    options: KeyframeAnimationOptions
  }[] = []
  Object.defineProperty(Element.prototype, "animate", {
    configurable: true,
    value: vi.fn((frames: Keyframe[], options: KeyframeAnimationOptions) => {
      calls.push({ frames, options })
      return { finished: Promise.resolve(), cancel: vi.fn() }
    }),
  })
  return calls
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(document, "hasFocus").mockReturnValue(true)
  // jsdom has no layout engine. Height comes from a `data-h` attribute, which
  // is how a band or a panel is given a size in these tests.
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    function (this: Element) {
      const height = Number(this.getAttribute("data-h") ?? 0)
      const width = Number(this.getAttribute("data-w") ?? 0)
      return {
        x: 0,
        y: 0,
        top: 0,
        left: 0,
        right: width,
        bottom: height,
        width,
        height,
        toJSON: () => ({}),
      } as DOMRect
    },
  )
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query: string) => mediaQueryList(query, false)),
  )
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  resetFirstRunShown()
  resetNavOverflow()
  // Both live on `body`, outside what `cleanup` unmounts.
  for (const node of document.querySelectorAll(
    '[data-slot="star-pop"], [data-slot="update-check-prompt"]',
  )) {
    node.remove()
  }
  window.localStorage.clear()
  document.documentElement.style.removeProperty("--shell-corner-clearance")
  document.documentElement.style.removeProperty("--star-prompt-clearance")
  Reflect.deleteProperty(document, "visibilityState")
  Reflect.deleteProperty(Element.prototype, "animate")
})

describe("when the star prompt becomes eligible", () => {
  it("stays hidden at four of the person's own requests", async () => {
    renderPrompt({ count: 4 })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("shows at five", async () => {
    await renderAndIdle({ count: 5 })
    expect(panel()).toBeInTheDocument()
  })

  it("reads no more of the caller's own requests than it needs", async () => {
    const { fetchMock } = await renderAndIdle({ count: 5 })
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining(
        `${API_ROOT}/organizations/me/usage?user_id=33333333-3333-3333-3333-333333333333&limit=5`,
      ),
      expect.anything(),
    )
  })

  it("does not ask for the count once the prompt is retired", async () => {
    window.localStorage.setItem("otari.starPrompt.retired", "dismissed")
    const { fetchMock } = await renderAndIdle({ count: 5 })
    const askedForCount = fetchMock.mock.calls.some(([input]) =>
      String(input).includes("/organizations/me/usage"),
    )
    expect(askedForCount).toBe(false)
    expect(panel()).toBeNull()
  })

  it("stays hidden when the count read fails", async () => {
    renderPrompt({ countFails: true })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("stays hidden when the count is absent", async () => {
    renderPrompt({ countMissing: true })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("shows nothing when storage refuses the read", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("storage is off")
    })
    renderPrompt({ count: 5 })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })
})

describe("the quiet period", () => {
  it("waits five seconds of no input", async () => {
    renderPrompt({ count: 5 })
    await flush()
    await advance(IDLE_MS - 1)
    expect(panel()).toBeNull()
    await advance(1)
    expect(panel()).toBeInTheDocument()
  })

  it("restarts when input lands inside the five seconds", async () => {
    renderPrompt({ count: 5 })
    await flush()
    await advance(4_900)
    window.dispatchEvent(new Event("pointerdown"))
    await advance(100)
    expect(panel()).toBeNull()
    await advance(4_900)
    expect(panel()).toBeInTheDocument()
  })

  it("does not count down while the window is unfocused", async () => {
    vi.spyOn(document, "hasFocus").mockReturnValue(false)
    renderPrompt({ count: 5 })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()

    vi.spyOn(document, "hasFocus").mockReturnValue(true)
    window.dispatchEvent(new Event("focus"))
    await advance(IDLE_MS)
    expect(panel()).toBeInTheDocument()
  })

  it("stays once shown when input continues", async () => {
    await renderAndIdle({ count: 5 })
    window.dispatchEvent(new Event("keydown"))
    await advance(1_000)
    expect(panel()).toBeInTheDocument()
  })
})

describe("when the star prompt waits", () => {
  it("waits while the rail is collapsed", async () => {
    renderPrompt({ count: 5, isCollapsed: true })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("waits while a shell band is up", async () => {
    renderPrompt({ count: 5, bandsHeight: 40 })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
    // A wait never retires it.
    expect(readStoredStarPrompt()?.retired).toBeNull()
  })

  it("waits on a load that showed the first run", async () => {
    markFirstRunShown()
    renderPrompt({ count: 5 })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("waits while the gateway is down", async () => {
    const { goDown } = await renderAndIdle({ count: 5 })
    expect(panel()).toBeInTheDocument()

    goDown()
    fireEvent.click(screen.getByRole("button", { name: "fail" }))
    await advance(5_000)
    expect(panel()).toBeNull()
  })

  it("floats over Activity alone on a phone", async () => {
    renderPrompt({ count: 5, mode: "floating", isActivityRoute: false })
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()

    cleanup()
    await renderAndIdle({ count: 5, mode: "floating", isActivityRoute: true })
    expect(panel()).toBeInTheDocument()
  })
})

describe("the rail's room", () => {
  // jsdom lays nothing out: the nav's box and scroll height are set by hand, and
  // each row's height comes from its `data-h`.
  function sizeNav(client: number) {
    const nav = document.querySelector<HTMLElement>('nav[aria-label="Sidebar"]')
    if (nav === null) throw new Error("no rail nav")
    const size = { client, scroll: client }
    Object.defineProperty(nav, "clientHeight", {
      configurable: true,
      get: () => size.client,
    })
    Object.defineProperty(nav, "scrollHeight", {
      configurable: true,
      get: () => size.scroll,
    })
    return { nav, size }
  }

  async function addRow(nav: HTMLElement, height: number) {
    await act(async () => {
      const row = document.createElement("div")
      row.setAttribute("data-h", String(height))
      nav.appendChild(row)
    })
  }

  // A 400px nav leaves 400 - 153 - 12 = 235px of rows beside the panel.
  it("does not dock when the rail fills during the quiet period", async () => {
    renderPrompt({ count: 5 })
    const { nav } = sizeNav(400)
    await addRow(nav, 100)
    await flush()

    await advance(IDLE_MS - 1_000)
    await addRow(nav, 200)
    await advance(1_000)

    expect(panel()).toBeNull()
  })

  it("gives up for the load once docking made the nav scroll", async () => {
    renderPrompt({ count: 5 })
    const { nav, size } = sizeNav(400)
    await addRow(nav, 200)
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeInTheDocument()

    // The panel came out taller than the estimate, and the nav now scrolls.
    size.scroll = 450
    await addRow(nav, 0)
    expect(panel()).toBeNull()

    // Without it the estimate fits again, which must not dock it a second time.
    size.scroll = 400
    await addRow(nav, 0)
    await advance(IDLE_MS)
    expect(panel()).toBeNull()

    // Nor once a resize to phone width and back has remounted it.
    cleanup()
    renderPrompt({ count: 5 })
    await addRow(sizeNav(400).nav, 200)
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()
  })

  it("starts the quiet period only once the rail has room", async () => {
    renderPrompt({ count: 5 })
    const { nav, size } = sizeNav(400)
    await addRow(nav, 300)
    await flush()
    await advance(IDLE_MS)
    expect(panel()).toBeNull()

    // The window grows, and the person is typing as it does.
    size.client = 600
    size.scroll = 600
    await addRow(nav, 0)
    fireEvent.keyDown(window, { key: "a" })
    await advance(1_000)
    expect(panel()).toBeNull()

    await advance(IDLE_MS)
    expect(panel()).toBeInTheDocument()
  })
})

describe("retiring the star prompt", () => {
  it("retires on Dismiss and puts focus on the rail's current row", async () => {
    await renderAndIdle({ count: 5 })

    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    await flush()

    expect(panel()).toBeNull()
    expect(readStoredStarPrompt()?.retired).toBe("dismissed")
    expect(screen.getByRole("link", { name: "Activity" })).toHaveFocus()
  })

  it("retires on Star", async () => {
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())

    link.click()
    await advance(MOMENT_MS + HOLD_MS)

    expect(panel()).toBeNull()
    expect(readStoredStarPrompt()?.retired).toBe("starred")
  })

  it("leaves focus where the person put it while the panel was leaving", async () => {
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())
    link.focus()

    link.click()
    const elsewhere = screen.getByRole("button", { name: "fail" })
    elsewhere.focus()
    await advance(MOMENT_MS + HOLD_MS)

    expect(panel()).toBeNull()
    expect(elsewhere).toHaveFocus()
  })

  it("puts focus on the page when the current row cannot take it", async () => {
    await renderAndIdle({ count: 5 })
    // A row inside a closed group refuses focus.
    vi.spyOn(
      screen.getByRole("link", { name: "Activity" }),
      "focus",
    ).mockImplementation(() => undefined)

    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    await flush()

    expect(panel()).toBeNull()
    expect(document.getElementById("main-content")).toHaveFocus()
  })

  it("counts a middle click on Star as Star, and not a right click", async () => {
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })

    fireEvent(link, new MouseEvent("auxclick", { bubbles: true, button: 2 }))
    await advance(MOMENT_MS + HOLD_MS)
    expect(panel()).toBeInTheDocument()
    expect(readStoredStarPrompt()?.retired).toBeNull()

    fireEvent(link, new MouseEvent("auxclick", { bubbles: true, button: 1 }))
    await advance(MOMENT_MS + HOLD_MS)
    expect(panel()).toBeNull()
    expect(readStoredStarPrompt()?.retired).toBe("starred")
  })

  it("plays Pop once however many times Star is pressed", async () => {
    stubAnimations()
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())

    link.click()
    link.click()
    link.click()

    expect(document.querySelectorAll('[data-slot="star-pop"]')).toHaveLength(1)
    await advance(MOMENT_MS + HOLD_MS)
    expect(panel()).toBeNull()
  })

  it("plays Pop with a ring and six rays", async () => {
    const calls = stubAnimations()
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())

    link.click()

    const layer = document.querySelector('[data-slot="star-pop"]')
    expect(layer?.children).toHaveLength(7)
    // The glyph, the ring, and the six rays.
    expect(calls).toHaveLength(8)
    await advance(MOMENT_MS + HOLD_MS)
    expect(panel()).toBeNull()
  })

  it("keeps the reduced-motion path: no Pop, a fade with no movement", async () => {
    vi.stubGlobal("matchMedia", (query: string) =>
      mediaQueryList(query, query.includes("prefers-reduced-motion")),
    )
    const calls = stubAnimations()
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())

    link.click()
    await flush()

    expect(document.querySelectorAll('[data-slot="star-pop"]')).toHaveLength(0)
    expect(panel()).toBeNull()
    expect(readStoredStarPrompt()?.retired).toBe("starred")
    const exit = calls.find((call) => call.options.duration === 150)
    expect(exit).toBeDefined()
    for (const frame of exit?.frames ?? []) {
      expect(frame).not.toHaveProperty("transform")
    }
  })

  it("uses its own clearance and leaves a superset's alone", async () => {
    document.documentElement.style.setProperty(
      "--shell-corner-clearance",
      "48px",
    )
    await renderAndIdle({ count: 5, mode: "floating", isActivityRoute: true })
    expect(
      document.documentElement.style.getPropertyValue(
        "--star-prompt-clearance",
      ),
    ).toBe("calc(0px + 16px)")

    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    await flush()

    expect(panel()).toBeNull()
    expect(
      document.documentElement.style.getPropertyValue(
        "--star-prompt-clearance",
      ),
    ).toBe("")
    expect(
      document.documentElement.style.getPropertyValue(
        "--shell-corner-clearance",
      ),
    ).toBe("48px")
  })

  it("holds Pop while the tab is hidden, then replays it once", async () => {
    stubAnimations()
    let visibility: DocumentVisibilityState = "visible"
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => visibility,
    })
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())
    const layers = () =>
      document.querySelectorAll('[data-slot="star-pop"]').length

    link.click()
    expect(layers()).toBe(1)

    // The new tab takes focus before the moment ends.
    visibility = "hidden"
    document.dispatchEvent(new Event("visibilitychange"))
    expect(layers()).toBe(0)

    // Returning plays it once, and only once.
    visibility = "visible"
    document.dispatchEvent(new Event("visibilitychange"))
    await flush()
    expect(layers()).toBe(1)
    document.dispatchEvent(new Event("visibilitychange"))
    expect(layers()).toBe(1)
  })

  it("drops the replay when the panel left while the tab was hidden", async () => {
    stubAnimations()
    let visibility: DocumentVisibilityState = "visible"
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => visibility,
    })
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })
    link.addEventListener("click", (event) => event.preventDefault())
    const layers = () =>
      document.querySelectorAll('[data-slot="star-pop"]').length

    link.click()
    visibility = "hidden"
    document.dispatchEvent(new Event("visibilitychange"))

    // The update question opens while the person is on GitHub, and the panel
    // waits for it.
    const question = document.createElement("div")
    question.dataset.slot = "update-check-prompt"
    await act(async () => {
      document.body.appendChild(question)
    })
    expect(panel()).toBeNull()

    visibility = "visible"
    document.dispatchEvent(new Event("visibilitychange"))
    await flush()
    expect(layers()).toBe(0)
  })

  it("keeps the button's external-link contract", async () => {
    await renderAndIdle({ count: 5 })
    const link = screen.getByRole("link", { name: /Star on GitHub/ })

    expect(link).toHaveAccessibleName("Star on GitHub (opens in a new tab)")
    expect(link).toHaveAttribute("href", "https://github.com/mozilla-ai/otari")
    expect(link).toHaveAttribute("target", "_blank")
    expect(link).toHaveAttribute("rel", "noopener noreferrer")
    expect(link.textContent).toContain("(opens in a new tab)")
    expect(link.querySelector(".sr-only")?.textContent).toBe(
      "(opens in a new tab)",
    )
  })
})
