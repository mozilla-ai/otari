import { Outlet } from "@tanstack/react-router"
import { screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { organizationContext } from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"
import { ToolsOverview } from "./ToolsOverview"

type Read = "tools" | "web" | "workspace"

const TOOLS = ["otari_web_search", "otari_web_fetch", "otari_code_execution"]

/** An overview of Platform, an owner's by default, with whichever reads refused. */
async function renderOverview(
  refused: Read[] = [],
  role = "owner",
  offered: boolean = true,
  webSearch: { configured: boolean; enabled: boolean } = {
    configured: true,
    enabled: false,
  },
  webFetch: { configured: boolean; enabled: boolean; reason: string | null } = {
    configured: true,
    enabled: true,
    reason: null,
  },
) {
  const refuse = () => Response.json({ detail: "Forbidden" }, { status: 403 })
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url === `${API_ROOT}/organizations/me`) {
      return Response.json(
        organizationContext({
          role,
          deployment_operator: false,
          workspace_memberships: [
            { workspace_id: "ws-platform", name: "Platform", role: "admin" },
          ],
        }),
      )
    }
    if (url === `${API_ROOT}/tools`) {
      if (refused.includes("tools")) return refuse()
      return Response.json({
        data: TOOLS.map((id) => ({ id, available: offered })),
      })
    }
    if (url.endsWith("/web-search")) {
      return refused.includes("web")
        ? refuse()
        : Response.json({ enabled: webSearch.enabled })
    }
    // What Platform's requests may declare, which any member may read.
    if (url.includes("/playground/tools")) {
      if (refused.includes("workspace")) return refuse()
      const on = { configured: true, enabled: true, reason: null }
      return Response.json({
        web_search: {
          ...webSearch,
          reason: webSearch.enabled ? null : "Turned off for this workspace.",
        },
        web_fetch: webFetch,
        code_execution: on,
        files: on,
        mcp_servers: [],
      })
    }
    if (url.endsWith("/code-execution-policy")) {
      return Response.json({ enabled: false })
    }
    return Response.json({ data: [], count: 0 })
  })
  await renderWithRouter(<ToolsOverview />, {
    shell: (
      <Provider>
        <SelectedWorkspaceProvider>
          <Outlet />
        </SelectedWorkspaceProvider>
      </Provider>
    ),
  })
}

async function row(name: string) {
  return screen.findByRole("link", { name: new RegExp(`^${name}`) })
}

describe("the Tools overview", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("says what is off once it has read it", async () => {
    await renderOverview()
    expect(
      await within(await row("Web search")).findByText("Off"),
    ).toBeVisible()
  })

  it("lists the tools and not the MCP servers, which have a page of their own", async () => {
    await renderOverview()
    await row("Web search")
    expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual(
      [
        expect.stringMatching(/^Web search/),
        expect.stringMatching(/^Web fetch/),
        expect.stringMatching(/^Code execution/),
      ],
    )
    expect(screen.queryByRole("link", { name: /^MCP servers/ })).toBeNull()
  })

  it("tells a member which tools their workspace has off", async () => {
    await renderOverview([], "member")
    const web = await row("Web search")
    expect(await within(web).findByText("Off")).toBeVisible()
    expect(
      within(web).getByText(/^Turned off for this workspace\./),
    ).toBeVisible()
    expect(
      await within(await row("Web fetch")).findByText("Available"),
    ).toBeVisible()
  })

  it("reads a tool the deployment does not offer as available when the workspace's own key serves it", async () => {
    // The deployment has no search backend, and the workspace's organization
    // key answers its searches, which the deployment's answer cannot see.
    await renderOverview([], "owner", false, {
      configured: true,
      enabled: true,
    })
    const web = await row("Web search")
    expect(await within(web).findByText("On")).toBeVisible()
    expect(within(web).queryByText(/Not set up on this deployment/)).toBeNull()
  })

  it("shows a manager the reason web fetch is off here, not its switch alone", async () => {
    // The workspace's own answer can say fetch is off when the organization's
    // key cannot run it, while the manager's own row only says allowed.
    await renderOverview(
      [],
      "owner",
      true,
      { configured: true, enabled: true },
      {
        configured: true,
        enabled: false,
        reason: "The organization's fetch key is not usable.",
      },
    )
    const web = await row("Web fetch")
    expect(await within(web).findByText("Off")).toBeVisible()
    expect(
      within(web).getByText(/^The organization's fetch key is not usable\./),
    ).toBeVisible()
  })

  it("does not call a tool off when its switch could not be read", async () => {
    await renderOverview(["web"])
    const web = await row("Web search")
    expect(await within(web).findByText("Could not read")).toBeVisible()
    expect(within(web).queryByText("Off")).toBeNull()
    expect(screen.getByRole("alert")).toBeVisible()
  })

  it("does not call web search unavailable when the workspace's own answer could not be read", async () => {
    // An organization's key may serve it, which only that answer says.
    await renderOverview(["workspace"], "owner", false)
    const web = await row("Web search")
    expect(await within(web).findByText("Could not read")).toBeVisible()
    const code = await row("Code execution")
    expect(within(code).getByText("Unavailable")).toBeVisible()
  })

  it("does not call a tool unavailable when the deployment's tools could not be read", async () => {
    await renderOverview(["tools"])
    const code = await row("Code execution")
    expect(await within(code).findByText("Could not read")).toBeVisible()
    expect(within(code).queryByText("Unavailable")).toBeNull()
  })
})
