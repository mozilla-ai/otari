import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { SubagentSavings } from "@/client"
import { RouterSavingsPage } from "@/features/routerSavings/RouterSavingsPage"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
  savingsAmounts,
  subagentSavings,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

/** Answers the savings read with `savings`, and returns every URL asked for. */
function mockApi(
  savings: SubagentSavings | "refused" = subagentSavings(),
  members = [organizationMember()],
  memberships: { workspace_id: string; name: string; role: string }[] = [],
  isOperator = true,
) {
  const urls: string[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    urls.push(url)
    if (url.includes(`${API_ROOT}/organizations/me/subagent-savings`)) {
      return savings === "refused"
        ? jsonResponse({ detail: "The savings could not be read" }, 500)
        : jsonResponse(savings)
    }
    if (url.includes(`${API_ROOT}/organizations/me/members`)) {
      return jsonResponse({ data: members, count: members.length })
    }
    if (url.endsWith(`${API_ROOT}/organizations/me`)) {
      return jsonResponse(
        organizationContext({
          workspace_memberships: memberships,
          deployment_operator: isOperator,
        }),
      )
    }
    return jsonResponse({ detail: `unmocked ${url}` }, 500)
  })
  return urls
}

function renderPage({ withProvider = false } = {}) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>
        {withProvider ? (
          <SelectedWorkspaceProvider>
            <RouterSavingsPage />
          </SelectedWorkspaceProvider>
        ) : (
          <RouterSavingsPage />
        )}
      </QueryClientProvider>
    </DeploymentProvider>,
    { url: "/router-savings" },
  )
}

const savingsRequests = (urls: string[]) =>
  urls.filter((url) => url.includes("/subagent-savings"))

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("RouterSavingsPage", () => {
  it("puts the saving rate first and the money it came from beside it", async () => {
    mockApi()
    await renderPage()

    // Four of the six recommendations are priced: $2.60 spent instead of
    // $8.10, which saves $5.50 and 67.9% of the baseline.
    expect(await screen.findByText("67.9%")).toBeInTheDocument()
    // Document order: the rate leads the strip, the figure follows it.
    expect(
      screen.getAllByText(/^(67\.9%|\$5\.50)$/).map((cell) => cell.textContent),
    ).toEqual(["67.9%", "$5.50"])
    expect(screen.getByText("$2.60 instead of $8.10")).toBeInTheDocument()
    expect(screen.getByText("$1.38")).toBeInTheDocument()
    expect(screen.getByText("4 counted")).toBeInTheDocument()
    // The router's own cost is a figure, not a subline under another one.
    const strip = screen
      .getByText("Saving rate")
      .closest<HTMLElement>(".otari-kpis")!
    expect(within(strip).getByText("$0.10")).toBeInTheDocument()
    expect(screen.getByText("6 recommendations")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Of 6 recommendations: 1 measured, 3 estimated, 1 not reported, 1 not priced.",
      ),
    ).toBeInTheDocument()
  })

  it("shows a subagent type that lost money as a loss", async () => {
    mockApi()
    await renderPage()

    const table = await screen.findByRole("grid", {
      name: "Savings by subagent type",
    })
    const plan = within(table).getByRole("row", { name: /Plan/ })
    expect(within(plan).getByText("-$0.21")).toBeInTheDocument()
    const explore = within(table).getByRole("row", { name: /Explore/ })
    expect(within(explore).getByText("Mixed")).toBeInTheDocument()
  })

  it("says a swap with no price is not priced instead of showing zero", async () => {
    mockApi()
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "By model switch" }),
    )
    const table = await screen.findByRole("grid", {
      name: "Savings by model switch",
    })
    const unpriced = within(table).getByRole("row", {
      name: /instead of opus/,
    })
    // Once, not in every money cell of the row.
    expect(within(unpriced).getByText("Not priced")).toBeInTheDocument()
    expect(within(unpriced).queryByText("$0.00")).not.toBeInTheDocument()
  })

  it("marks a net loss on the saving and on its rate", async () => {
    mockApi(
      subagentSavings({
        totals: {
          gross_saved: -0.2,
          net_saved: -0.3,
          estimated: 1,
          measured: 0,
        },
      }),
    )
    await renderPage()

    // The saving, and the same loss divided across the one priced subagent.
    expect(await screen.findAllByText("-$0.30")).toHaveLength(2)
    // -$0.30 against the $8.10 baseline.
    expect(screen.getByText("-3.7%")).toBeInTheDocument()
    expect(screen.getAllByText("LOSS")).toHaveLength(2)
  })

  it("keeps the basis column only where the rows do not share one", async () => {
    mockApi()
    await renderPage()

    // Explore is Mixed, Plan is Estimated.
    const mixed = await screen.findByRole("grid", {
      name: "Savings by subagent type",
    })
    expect(
      within(mixed).getByRole("columnheader", { name: "Basis" }),
    ).toBeInTheDocument()
    expect(
      within(mixed).getByRole("columnheader", { name: "Saved %" }),
    ).toBeInTheDocument()
  })

  it("drops the basis column where every row is estimated", async () => {
    mockApi(
      subagentSavings({
        by_agent_type: [
          {
            ...savingsAmounts({
              decisions: 2,
              with_outcome: 2,
              estimated: 2,
              baseline_cost: 1,
              actual_cost: 0.5,
              net_saved: 0.5,
            }),
            agent_type: "Explore",
          },
        ],
      }),
    )
    await renderPage()

    const table = await screen.findByRole("grid", {
      name: "Savings by subagent type",
    })
    expect(
      within(table).queryByRole("columnheader", { name: "Basis" }),
    ).not.toBeInTheDocument()
  })

  it("shows the subagent types until the model switch tab is taken", async () => {
    mockApi()
    await renderPage()

    expect(
      await screen.findByRole("grid", { name: "Savings by subagent type" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("grid", { name: "Savings by model switch" }),
    ).toBeNull()

    await userEvent.click(
      screen.getByRole("button", { name: "By model switch" }),
    )

    const switches = await screen.findByRole("grid", {
      name: "Savings by model switch",
    })
    expect(
      within(switches).getByText("instead of claude-opus-5 · 3 subagents"),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("grid", { name: "Savings by subagent type" }),
    ).toBeNull()

    await userEvent.click(
      screen.getByRole("button", { name: "By subagent type" }),
    )

    expect(
      await screen.findByRole("grid", { name: "Savings by subagent type" }),
    ).toBeInTheDocument()
  })

  it("leaves out the subagents that ran on the model they started on", async () => {
    mockApi(
      subagentSavings({
        by_swap: [
          {
            ...savingsAmounts({
              decisions: 3,
              with_outcome: 3,
              estimated: 3,
              baseline_cost: 6.1,
              actual_cost: 1.5,
              router_cost: 0.07,
              net_saved: 4.53,
            }),
            baseline_model: "anthropic:claude-opus-5",
            ran_on: "claude-haiku-5",
          },
          {
            ...savingsAmounts({
              decisions: 2,
              with_outcome: 2,
              estimated: 2,
              baseline_cost: 2,
              actual_cost: 1.2,
              net_saved: 0.8,
            }),
            baseline_model: "anthropic:claude-fable-5-2",
            ran_on: "claude-fable-5-2",
          },
        ],
      }),
    )
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "By model switch" }),
    )

    const switches = await screen.findByRole("grid", {
      name: "Savings by model switch",
    })
    expect(
      within(switches).getByRole("row", { name: /claude-haiku-5/ }),
    ).toBeInTheDocument()
    expect(within(switches).queryByText("claude-fable-5-2")).toBeNull()
  })

  it("keeps how the money is counted behind a disclosure", async () => {
    mockApi()
    await renderPage()

    const trigger = await screen.findByRole("button", {
      name: "How this is counted",
    })
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(
      screen.getByText(/Every recommendation's cost comes off/),
    ).not.toBeVisible()

    await userEvent.click(trigger)

    expect(trigger).toHaveAttribute("aria-expanded", "true")
    expect(
      screen.getByText(/Every recommendation's cost comes off/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Both costs price the same tokens/),
    ).toBeInTheDocument()
  })

  const noRouter = () =>
    subagentSavings({
      recommender_available: false,
      totals: savingsAmounts(),
      series: [],
      by_agent_type: [],
      by_swap: [],
    })

  it("sends an operator to set up a router when none is on", async () => {
    mockApi(noRouter())
    await renderPage()

    expect(
      await screen.findByRole("heading", { name: "No subagent router yet" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Set up a subagent router" }),
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Read how/ })).toHaveAttribute(
      "href",
      expect.stringContaining("routing.md#subagent-routers"),
    )
  })

  it("tells anyone else who sets the router up, with nothing to press", async () => {
    mockApi(noRouter(), [organizationMember()], [], false)
    await renderPage()

    expect(
      await screen.findByText(/A deployment operator sets one up/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Set up a subagent router" }),
    ).toBeNull()
  })

  it("shows how to set up each coding agent when a router is on and nothing was asked", async () => {
    mockApi(
      subagentSavings({
        totals: { ...savingsAmounts(), no_outcome: 0, unpriced: 0 },
        series: [],
        by_agent_type: [],
        by_swap: [],
      }),
    )
    await renderPage()

    expect(
      await screen.findByRole("heading", { name: /No subagents routed/ }),
    ).toBeInTheDocument()
    expect(screen.getByText("otari routing on")).toBeInTheDocument()
    expect(
      screen.getByText(/\/plugin install otari-router@otari/),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: /Claude Code guide/ }),
    ).toHaveAttribute("href", expect.stringContaining("claude-code.md"))
    expect(screen.queryByText(/pi install/)).toBeNull()

    await userEvent.click(screen.getByRole("button", { name: "pi" }))

    expect(
      screen.getByText("pi install npm:@mozilla-ai/pi-otari"),
    ).toBeInTheDocument()
    expect(screen.getByText(/"candidates"/)).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /pi guide/ })).toHaveAttribute(
      "href",
      expect.stringContaining("pi.md"),
    )
    expect(screen.queryByText(/\/plugin install/)).toBeNull()
  })

  it("says why there is no saving when no subagent has reported", async () => {
    mockApi(
      subagentSavings({
        totals: {
          ...savingsAmounts({
            decisions: 3,
            router_cost: 0.03,
            net_saved: -0.03,
          }),
          no_outcome: 3,
          unpriced: 0,
        },
        series: [],
        by_agent_type: [
          {
            ...savingsAmounts({
              decisions: 3,
              router_cost: 0.03,
              net_saved: -0.03,
            }),
            agent_type: "Explore",
          },
        ],
        by_swap: [],
      }),
    )
    await renderPage()

    expect(
      await screen.findByText(/reports from version\s+0\.2\.0/),
    ).toBeInTheDocument()
    const table = screen.getByRole("grid", {
      name: "Savings by subagent type",
    })
    expect(within(table).getAllByText("Not reported").length).toBeGreaterThan(0)
    expect(within(table).queryByText("Not priced")).not.toBeInTheDocument()
    // No priced outcome, so no saving is claimed, though the router was paid.
    // The rate says so too, rather than set the router's cost against nothing.
    expect(screen.getAllByText("No priced outcome yet")).toHaveLength(2)
    expect(screen.queryByText(/instead of/)).not.toBeInTheDocument()
    expect(screen.getByText("$0.03")).toBeInTheDocument()
  })

  it("reads the caller's own subagents under Just me", async () => {
    const urls = mockApi()
    await renderPage()
    await screen.findByText("67.9%")
    expect(savingsRequests(urls).at(-1)).not.toContain("user_id=")

    await userEvent.click(screen.getByRole("radio", { name: "Just me" }))

    await waitFor(() =>
      expect(savingsRequests(urls).at(-1)).toContain(
        `user_id=${organizationMember().attribution_user_id}`,
      ),
    )
  })

  it("does not show everyone's figures under Just me while the caller's own load", async () => {
    let answerMine: (response: Response) => void = () => {}
    const mine = new Promise<Response>((resolve) => {
      answerMine = resolve
    })
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes("/subagent-savings")) {
        return url.includes("user_id=") ? mine : jsonResponse(subagentSavings())
      }
      if (url.includes(`${API_ROOT}/organizations/me/members`)) {
        return jsonResponse({ data: [organizationMember()], count: 1 })
      }
      return jsonResponse(organizationContext())
    })
    await renderPage()
    await screen.findByText("67.9%")

    await userEvent.click(screen.getByRole("radio", { name: "Just me" }))

    await waitFor(() =>
      expect(screen.queryByText("67.9%")).not.toBeInTheDocument(),
    )
    answerMine(jsonResponse(subagentSavings({ totals: { net_saved: 1.25 } })))
    expect(await screen.findByText("15.4%")).toBeInTheDocument()
    expect(screen.getByText("$1.25")).toBeInTheDocument()
    expect(screen.queryByText("67.9%")).not.toBeInTheDocument()
  })

  it("does not show everyone's figures as the caller's own when they have no id", async () => {
    const urls = mockApi(subagentSavings(), [])
    await renderPage()
    await screen.findByText("67.9%")

    await userEvent.click(screen.getByRole("radio", { name: "Just me" }))

    expect(
      await screen.findByRole("heading", {
        name: "Nothing is recorded under your name",
      }),
    ).toBeInTheDocument()
    expect(screen.queryByText("67.9%")).not.toBeInTheDocument()
    expect(
      savingsRequests(urls).every((url) => !url.includes("user_id=")),
    ).toBe(true)
  })

  it("says the caller's own usage could not be read instead of calling it empty", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes("/subagent-savings")) {
        return jsonResponse(subagentSavings())
      }
      if (url.includes(`${API_ROOT}/organizations/me/members`)) {
        return jsonResponse({ detail: "The roster could not be read" }, 500)
      }
      return jsonResponse(organizationContext())
    })
    await renderPage()
    await screen.findByText("67.9%")

    await userEvent.click(screen.getByRole("radio", { name: "Just me" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Your own usage could not be read",
    )
    expect(
      screen.queryByRole("heading", {
        name: "Nothing is recorded under your name",
      }),
    ).not.toBeInTheDocument()
  })

  it("says the workspaces could not be read instead of loading forever", async () => {
    const urls: string[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      urls.push(String(input))
      return jsonResponse({ detail: "The organization could not be read" }, 500)
    })
    await renderPage({ withProvider: true })

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Your workspaces could not be read",
    )
    expect(screen.queryByText("Loading…")).not.toBeInTheDocument()
    expect(savingsRequests(urls)).toEqual([])
  })

  it("reads the selected workspace's subagents and no others", async () => {
    window.localStorage.setItem(
      "otari.dashboard.selectedWorkspace",
      "ws-staging",
    )
    const urls = mockApi(
      subagentSavings(),
      [organizationMember()],
      [
        {
          workspace_id: "ws-default",
          name: "Default Workspace",
          role: "owner",
        },
        { workspace_id: "ws-staging", name: "Staging", role: "member" },
      ],
    )
    await renderPage({ withProvider: true })

    expect(await screen.findByText("67.9%")).toBeInTheDocument()
    expect(savingsRequests(urls)).not.toHaveLength(0)
    expect(
      savingsRequests(urls).every((url) =>
        url.includes("workspace_id=ws-staging"),
      ),
    ).toBe(true)
  })

  it("shows a read that failed", async () => {
    mockApi("refused")
    await renderPage()

    expect(
      await screen.findByText(/The savings could not be read/),
    ).toBeInTheDocument()
  })
})
