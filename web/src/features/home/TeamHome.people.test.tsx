import { Outlet } from "@tanstack/react-router"
import { screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { OrganizationMember } from "@/client"
import { TeamHome } from "@/features/home/TeamHome"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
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

const spender = (key: string, cost: number) => ({
  key,
  label: key,
  cost,
  tokens: 100,
  requests: 3,
  is_other: false,
})

function mockHome({
  members,
  byUser = [],
  isUsageFailing = false,
}: {
  /** Undefined answers the roster with a refusal. */
  members?: OrganizationMember[]
  byUser?: ReturnType<typeof spender>[]
  isUsageFailing?: boolean
}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    if (path === "/organizations/me") {
      return Response.json(
        organizationContext({ role: "owner", deployment_operator: false }),
      )
    }
    if (path === "/organizations/me/members") {
      return members
        ? Response.json({ data: members, count: members.length })
        : Response.json({ detail: "no" }, { status: 403 })
    }
    if (path.endsWith("/usage/summary")) {
      if (isUsageFailing)
        return Response.json({ detail: "no" }, { status: 403 })
      return Response.json({
        totals: usageTotals({ cost: 10, request_count: 9 }),
        series: [],
        by_user: byUser,
        by_api_key: [],
        by_model: [],
        by_provider: [],
        errors_by_status_code: [],
      })
    }
    if (path === "/organizations/me/spend-ceilings") {
      return Response.json({ data: [], count: 0 })
    }
    return Response.json([])
  })
}

async function renderHome(url = "/") {
  await renderWithRouter(<TeamHome />, {
    url,
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap({ surfaces: [...SURFACES] })}>
          <SelectedWorkspaceProvider>
            <Outlet />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
}

async function cutNames() {
  const group = await screen.findByRole("radiogroup", {
    name: "Break down by",
  })
  // Held, and not yet its final shape, until the roster and usage are read.
  await waitFor(() => expect(group.closest("[inert]")).toBeNull())
  return within(group)
    .getAllByRole("radio")
    .map((radio) => radio.closest("label")?.textContent)
}

describe("Home, the People cut", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("is left out for one member", async () => {
    mockHome({ members: [ADA], byUser: [spender("u-ada", 10)] })
    await renderHome()
    expect(await cutNames()).not.toContain("People")
  })

  it("is offered for two members", async () => {
    mockHome({ members: [ADA, WEI] })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("is offered when a member who has left still has spend", async () => {
    mockHome({
      members: [ADA],
      byUser: [spender("u-ada", 6), spender("u-gone", 4)],
    })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("is left out when the only other spend has no person behind it", async () => {
    mockHome({
      members: [ADA],
      byUser: [spender("u-ada", 6), { ...spender("", 4), key: null as never }],
    })
    await renderHome()
    expect(await cutNames()).not.toContain("People")
  })

  it("is offered when a member who has left only made free requests", async () => {
    mockHome({
      members: [ADA],
      byUser: [spender("u-ada", 6), spender("u-gone", 0)],
    })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("is offered for a departed user whose id is the word none", async () => {
    mockHome({
      members: [ADA],
      byUser: [spender("u-ada", 6), spender("none", 4)],
    })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("is offered when the usage cannot be read", async () => {
    mockHome({ members: [ADA], isUsageFailing: true })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("is offered when the roster cannot be read", async () => {
    mockHome({ members: undefined })
    await renderHome()
    expect(await cutNames()).toContain("People")
  })

  it("opens a link to it on API keys for one member", async () => {
    mockHome({ members: [ADA], byUser: [spender("u-ada", 10)] })
    await renderHome("/?by=people")
    await cutNames()
    expect(
      await screen.findByRole("grid", { name: "Spend by api keys" }),
    ).toBeVisible()
  })

  it("draws no People table for a link to it while the reads are pending", async () => {
    mockHome({ members: [ADA], byUser: [spender("u-ada", 10)] })
    await renderHome("/?by=people")
    // The table is loading, not People, until the reads say whether it stays.
    const grids = screen.queryAllByRole("grid", { name: "Spend by people" })
    for (const grid of grids)
      expect(within(grid).queryByText("Ada Lovelace")).toBeNull()
    await cutNames()
    expect(
      await screen.findByRole("grid", { name: "Spend by api keys" }),
    ).toBeVisible()
  })

  it("checks no option while a link to People is held", async () => {
    const mock = mockHome({ members: [ADA], byUser: [spender("u-ada", 10)] })
    const answer = mock.getMockImplementation() as typeof fetch
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    mock.mockImplementation(async (input, init) => {
      if (String(input).includes("/organizations/me/members")) await held
      return answer(input, init)
    })
    await renderHome("/?by=people")
    const group = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    for (const radio of within(group).getAllByRole("radio")) {
      expect(radio).not.toBeChecked()
    }
    release()
  })

  it("keeps the other cuts usable while the roster is read", async () => {
    const mock = mockHome({ members: [ADA, WEI] })
    const answer = mock.getMockImplementation() as typeof fetch
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    mock.mockImplementation(async (input, init) => {
      if (String(input).includes("/organizations/me/members")) await held
      return answer(input, init)
    })
    await renderHome()
    const group = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(group.closest("[inert]")).toBeNull()
    expect(within(group).getByRole("radio", { name: /API keys/ })).toBeEnabled()
    expect(within(group).queryByRole("radio", { name: /People/ })).toBeNull()
    release()
    expect(
      await within(group).findByRole("radio", { name: /People/ }),
    ).toBeInTheDocument()
  })

  it("lists the departed free user it offers People for", async () => {
    mockHome({
      members: [ADA],
      byUser: [spender("u-ada", 6), spender("u-gone", 0)],
    })
    await renderHome("/?by=people")
    expect(
      await screen.findByRole("grid", { name: "Spend by people" }),
    ).toBeVisible()
    expect(await screen.findByText(/u-gone/)).toBeVisible()
  })
})
