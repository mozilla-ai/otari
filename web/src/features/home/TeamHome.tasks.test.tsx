import { Outlet } from "@tanstack/react-router"
import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { TeamHome } from "@/features/home/TeamHome"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
  receipt,
  SURFACES,
  usageTotals,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const ADA = organizationMember({
  organization_member_id: "m-ada",
  user_id: "u-ada",
  attribution_user_id: "u-ada",
  full_name: "Ada Lovelace",
})
const WEI = organizationMember({
  organization_member_id: "m-wei",
  user_id: "u-wei",
  attribution_user_id: "u-wei",
  full_name: "Wei Zhang",
})

/** An owner's Home; returns every URL asked. */
async function renderTeamHome(url: string, surfaces: string[]) {
  const asked: URL[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    asked.push(new URL(String(input), "http://test"))
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    switch (path) {
      case "/organizations/me":
        return Response.json(
          organizationContext({ role: "owner", deployment_operator: false }),
        )
      case "/organizations/me/members":
        return Response.json({ data: [ADA, WEI], count: 2 })
      case "/organizations/me/receipts":
        return Response.json({
          start: "",
          end: "",
          items: [
            receipt({ branch: "feat/receipts", cost: 4.2 }),
            receipt({ repo: "acme/web", branch: "fix/typo", cost: 0.5 }),
          ],
        })
      case "/organizations/me/usage/cost":
        return Response.json({ cost: 0 })
      case "/organizations/me/usage/summary":
        return Response.json({
          totals: usageTotals({ cost: 10, request_count: 9 }),
          series: [],
          by_user: [],
          by_api_key: [],
          by_model: [],
          by_provider: [],
          errors_by_status_code: [],
        })
      case "/organizations/me/spend-ceilings":
      case "/workspaces":
        return Response.json({ data: [], count: 0 })
      default:
        return Response.json([])
    }
  })
  await renderWithRouter(<TeamHome />, {
    url,
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap({ surfaces })}>
          <SelectedWorkspaceProvider>
            <Outlet />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
  return asked
}

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("TeamHome, Tasks", () => {
  it("offers Tasks beside the other cuts where receipts is published", async () => {
    await renderTeamHome("/", [...SURFACES, "receipts"])
    const cuts = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(
      within(cuts)
        .getAllByRole("radio")
        .map((radio) => radio.closest("label")?.textContent),
    ).toEqual(["People", "API keys", "Models", "Providers", "Tasks"])
  })

  it("leaves Tasks out where it is not published", async () => {
    await renderTeamHome("/", [...SURFACES])
    const cuts = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(within(cuts).queryByText("Tasks")).toBeNull()
  })

  it("draws the tasks table instead of the spend table, dearest first", async () => {
    const asked = await renderTeamHome("/?by=tasks", [...SURFACES, "receipts"])

    const table = await screen.findByRole("grid", { name: "Spend by task" })
    await within(table).findByText("feat/receipts")
    const rows = within(table).getAllByRole("row").slice(1)
    expect(
      rows.map((row) => within(row).getByRole("rowheader").textContent),
    ).toEqual(["feat/receiptsacme/api", "fix/typoacme/web"])
    expect(
      screen.queryByRole("grid", { name: /^Spend by (?!task)/ }),
    ).toBeNull()

    // The organization's view reads every person's sessions: no user filter.
    const read = asked.find((url) => url.pathname.endsWith("/receipts"))
    expect(read?.searchParams.has("user_id")).toBe(false)
    expect(read?.searchParams.has("start_date")).toBe(true)
  })

  it("moves to the tasks table when Tasks is picked", async () => {
    await renderTeamHome("/", [...SURFACES, "receipts"])
    await userEvent
      .setup()
      .click(await screen.findByRole("radio", { name: "Tasks" }))

    expect(
      await screen.findByRole("grid", { name: "Spend by task" }),
    ).toBeVisible()
  })

  it("ignores ?by=tasks where receipts is not published", async () => {
    await renderTeamHome("/?by=tasks", [...SURFACES])
    expect(
      await screen.findByRole("grid", { name: "Spend by people" }),
    ).toBeVisible()
    expect(screen.queryByRole("grid", { name: "Spend by task" })).toBeNull()
  })
})
