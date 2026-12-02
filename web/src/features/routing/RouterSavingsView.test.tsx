import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { Outlet } from "@tanstack/react-router"
import { screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { RouterSavingsView } from "@/features/routing/RouterSavingsView"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
  SURFACES,
  subagentSavings,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi() {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.includes(`${API_ROOT}/organizations/me/subagent-savings`)) {
      return jsonResponse(subagentSavings())
    }
    if (url.includes(`${API_ROOT}/organizations/me/members`)) {
      return jsonResponse({ data: [organizationMember()], count: 1 })
    }
    if (url.endsWith(`${API_ROOT}/organizations/me`)) {
      return jsonResponse(organizationContext())
    }
    return jsonResponse({})
  })
}

function renderView(surfaces: string[]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(<RouterSavingsView />, {
    url: "/router-savings",
    shell: (
      <DeploymentProvider value={bootstrap({ surfaces })}>
        <QueryClientProvider client={client}>
          <SelectedWorkspaceProvider>
            <Outlet />
          </SelectedWorkspaceProvider>
        </QueryClientProvider>
      </DeploymentProvider>
    ),
    routes: [{ path: "/routing", element: <p>Routing policies</p> }],
  })
}

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("RouterSavingsView", () => {
  it("opens as Routing's Savings tab", async () => {
    mockApi()
    await renderView(SURFACES)

    expect(
      await screen.findByRole("heading", { name: "Routing" }),
    ).toBeInTheDocument()
    const tabs = within(
      screen.getByRole("navigation", { name: "Routing views" }),
    )
    expect(tabs.getByRole("link", { name: "Savings" })).toHaveAttribute(
      "aria-current",
      "page",
    )
    expect(tabs.getByRole("link", { name: "Policies" })).toHaveAttribute(
      "href",
      "/routing",
    )
  })

  it("sends a deployment that does not serve the savings to Routing", async () => {
    mockApi()
    await renderView(
      SURFACES.filter((surface) => surface !== "subagent_savings"),
    )

    expect(await screen.findByText("Routing policies")).toBeInTheDocument()
    expect(
      screen.queryByRole("navigation", { name: "Routing views" }),
    ).toBeNull()
  })
})
