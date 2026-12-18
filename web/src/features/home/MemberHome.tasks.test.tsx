import { Outlet } from "@tanstack/react-router"
import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { MemberHome } from "@/features/home/MemberHome"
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

const PLATFORM = "ws-platform"

const WEI = organizationMember({
  organization_member_id: "om-wei",
  user_id: "login-wei",
  attribution_user_id: "user-wei",
  full_name: "Wei Zhang",
  role: "member",
})

const AS_WEI = organizationContext({
  role: "member",
  organization_member_id: "om-wei",
  caller: {
    user_id: "login-wei",
    email: null,
    full_name: "Wei Zhang",
    has_password: true,
    claims_deployment: false,
    signs_in_with_a_provider: false,
  },
  deployment_operator: false,
})

/** Wei's Home; returns every URL asked. */
async function renderMemberHome(
  url: string,
  surfaces: string[],
  roster: "ok" | "unattributed" | "refused" = "ok",
) {
  const asked: URL[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    asked.push(new URL(String(input), "http://test"))
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    switch (path) {
      case "/organizations/me":
        return Response.json(AS_WEI)
      case "/organizations/me/members":
        if (roster === "refused") {
          return Response.json({ detail: "roster boom" }, { status: 403 })
        }
        return Response.json({
          data: [roster === "ok" ? WEI : { ...WEI, attribution_user_id: null }],
          count: 1,
        })
      case "/organizations/me/receipts":
        return Response.json({
          start: "",
          end: "",
          items: [receipt()],
          has_more: false,
        })
      case "/organizations/me/usage/cost":
        return Response.json({ cost: 0 })
      case "/organizations/me/usage/summary":
        return Response.json({
          totals: usageTotals({ cost: 2, request_count: 3 }),
          series: [],
          by_api_key: [],
          by_model: [],
          by_provider: [],
          by_user: [],
          errors_by_status_code: [],
        })
      default:
        return Response.json({ data: [], count: 0 })
    }
  })
  await renderWithRouter(
    <MemberHome workspaceId={PLATFORM} workspace="Platform" />,
    {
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
    },
  )
  return asked
}

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("MemberHome, Tasks", () => {
  it("offers Tasks only where the receipts surface is published", async () => {
    await renderMemberHome("/", [...SURFACES, "receipts"])
    const cuts = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(
      within(cuts)
        .getAllByRole("radio")
        .map((radio) => radio.closest("label")?.textContent),
    ).toEqual(["API keys", "Models", "Providers", "Tasks"])
  })

  it("leaves Tasks out where the surface is not published", async () => {
    await renderMemberHome("/", [...SURFACES])
    const cuts = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(within(cuts).queryByText("Tasks")).toBeNull()
  })

  it("falls back to the first cut when ?by=tasks names an unpublished one", async () => {
    await renderMemberHome("/?by=tasks", [...SURFACES])
    expect(
      await screen.findByRole("grid", { name: "Your spend by api keys" }),
    ).toBeVisible()
  })

  it("draws the tasks table instead of the spend table, narrowed to the caller", async () => {
    const asked = await renderMemberHome("/?by=tasks", [
      ...SURFACES,
      "receipts",
    ])

    const table = await screen.findByRole("grid", { name: "Spend by task" })
    await within(table).findByText("feat/receipts")
    expect(screen.queryByRole("grid", { name: /Your spend by/ })).toBeNull()

    const read = asked.find((url) => url.pathname.endsWith("/receipts"))
    expect(read?.searchParams.get("user_id")).toBe("user-wei")
    expect(read?.searchParams.get("workspace_id")).toBe(PLATFORM)
    expect(read?.searchParams.has("start_date")).toBe(true)
  })

  it("says so, and reads nothing, when the caller has no billing id", async () => {
    const asked = await renderMemberHome(
      "/?by=tasks",
      [...SURFACES, "receipts"],
      "unattributed",
    )

    expect(
      await screen.findByText(/Tasks are read for the account/),
    ).toBeVisible()
    expect(screen.queryByRole("grid", { name: "Spend by task" })).toBeNull()
    expect(asked.some((url) => url.pathname.endsWith("/receipts"))).toBe(false)
  })

  it("shows the error when who the caller is cannot be read", async () => {
    await renderMemberHome("/?by=tasks", [...SURFACES, "receipts"], "refused")

    expect((await screen.findAllByText(/roster boom/)).length).toBeGreaterThan(
      0,
    )
    expect(screen.queryByRole("grid", { name: "Spend by task" })).toBeNull()
  })

  it("moves to the tasks table when Tasks is picked", async () => {
    await renderMemberHome("/", [...SURFACES, "receipts"])
    await userEvent
      .setup()
      .click(await screen.findByRole("radio", { name: "Tasks" }))

    expect(
      await screen.findByRole("grid", { name: "Spend by task" }),
    ).toBeVisible()
  })
})
