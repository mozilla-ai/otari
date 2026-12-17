import { Outlet } from "@tanstack/react-router"
import { screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { HomeAccount } from "@/features/home/overlayHomeAccount"
import { TeamHome } from "@/features/home/TeamHome"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
  usageTotals,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const account = vi.hoisted(() => ({
  current: { tiles: [] } as HomeAccount,
}))

vi.mock("@/features/home/overlayHomeAccount", () => ({
  useHomeAccount: () => account.current,
}))

function mockApi() {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = new URL(String(input), "http://test")
    const path = url.pathname.replace(
      new URL(API_ROOT, "http://test").pathname,
      "",
    )
    if (path === "/organizations/me") {
      return Response.json(
        organizationContext({ role: "owner", deployment_operator: false }),
      )
    }
    if (path === "/organizations/me/members") {
      return Response.json({ data: [organizationMember()], count: 1 })
    }
    if (path === "/organizations/me/usage/summary") {
      return Response.json({
        totals: usageTotals({ cost: 3, request_count: 10, error_count: 1 }),
        series: [],
        by_user: [],
        by_api_key: [],
        by_model: [],
        errors_by_status_code: [],
      })
    }
    if (path === "/organizations/me/spend-ceilings") {
      return Response.json({ data: [], count: 0 })
    }
    return Response.json([])
  })
}

async function renderHome() {
  await renderWithRouter(<TeamHome />, {
    url: "/",
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <SelectedWorkspaceProvider>
            <Outlet />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
}

const labels = () =>
  Array.from(document.querySelectorAll(".text-overline")).map(
    (node) => node.textContent,
  )

describe("Home, the figures", () => {
  beforeEach(mockApi)
  afterEach(() => {
    vi.restoreAllMocks()
    account.current = { tiles: [] }
  })

  it("shows Failures and no team budget when the edition adds no figure", async () => {
    await renderHome()
    expect(await screen.findByText("Failures")).toBeVisible()
    expect(screen.queryByText("Team budget")).toBeNull()
    expect(screen.queryByText("Set a team budget")).toBeNull()
    expect(labels()).toEqual([
      "Spent, 30 days",
      "Failures",
      "Tokens, 30 days",
      "People active",
    ])
  })

  it("puts the edition's two figures after Spent, with their severity, in place of Failures", async () => {
    account.current = {
      tiles: [
        {
          label: "Monthly allowance",
          value: "100%",
          severity: { status: "alert", word: "Used up" },
          subline: "until Jan 5",
          graphic: <a href="/organization/billing">Turn on pay as you go</a>,
        },
        {
          label: "Balance",
          value: "$2.00",
          subline: "Pays what the plan doesn’t",
        },
      ],
    }
    await renderHome()
    expect(await screen.findByText("Monthly allowance")).toBeVisible()
    expect(screen.getByText("USED UP")).toBeVisible()
    expect(screen.getByText("until Jan 5")).toBeVisible()
    expect(
      screen.getByRole("link", { name: "Turn on pay as you go" }),
    ).toBeVisible()
    expect(screen.queryByText("Failures")).toBeNull()
    expect(labels()).toEqual([
      "Spent, 30 days",
      "Monthly allowance",
      "Balance",
      "Tokens, 30 days",
      "People active",
    ])
  })

  it("keeps Failures beside a single figure, so the strip still holds five", async () => {
    account.current = {
      tiles: [
        { label: "Balance", value: "$42.10", subline: "about 25 days left" },
      ],
    }
    await renderHome()
    expect(await screen.findByText("Balance")).toBeVisible()
    expect(labels()).toEqual([
      "Spent, 30 days",
      "Balance",
      "Failures",
      "Tokens, 30 days",
      "People active",
    ])
  })
})
