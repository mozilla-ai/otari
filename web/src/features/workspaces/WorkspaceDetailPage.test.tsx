import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  Budget,
  OrganizationContext,
  WorkspaceBudgetDefault,
} from "@/client"
import { WorkspaceDetailPage } from "@/features/workspaces/WorkspaceDetailPage"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  budget,
  organizationContext,
  organizationMember,
  workspace,
  workspaceBudgetDefault,
  workspaceHostedProvider,
  workspaceMember,
} from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

const WORKSPACE = "44444444-4444-4444-4444-444444444444"

interface Request {
  url: string
  method: string
  body: unknown
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(
  opts: {
    context?: OrganizationContext
    budgets?: Budget[]
    budgetDefaults?: WorkspaceBudgetDefault[]
    budgetDefaultsStatus?: number
  } = {},
) {
  const context = opts.context ?? organizationContext()
  const budgetDefaults = opts.budgetDefaults ?? []
  const requests: Request[] = []

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    requests.push({
      url,
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })

    if (url.includes("/hosted-providers")) {
      return jsonResponse({ data: [workspaceHostedProvider()] })
    }
    if (url.includes("provider-keys")) {
      return jsonResponse({ data: [], count: 0 })
    }
    if (url.includes("member-budget-policies")) {
      if (method !== "GET") return jsonResponse({ message: "ok" })
      if (opts.budgetDefaultsStatus) {
        return jsonResponse(
          { detail: "The database is unavailable" },
          opts.budgetDefaultsStatus,
        )
      }
      return jsonResponse({
        data: budgetDefaults,
        count: budgetDefaults.length,
      })
    }
    if (url.includes(`${API_ROOT}/workspaces/${WORKSPACE}/members`)) {
      const members = [workspaceMember()]
      return jsonResponse({ data: members, count: members.length })
    }
    if (url.includes(`${API_ROOT}/workspaces/${WORKSPACE}/`)) {
      // The tools cards' own reads, which this page only hosts.
      return jsonResponse({ data: [], count: 0 })
    }
    if (url.includes(`${API_ROOT}/budgets`)) {
      return jsonResponse(opts.budgets ?? [])
    }
    if (url.includes(`${API_ROOT}/workspaces`)) {
      if (method === "GET") {
        return jsonResponse({ data: [workspace()], count: 1 })
      }
      return jsonResponse(workspace({ name: "Renamed" }))
    }
    if (url.includes(`${API_ROOT}/organizations/me/members`)) {
      const members = [organizationMember()]
      return jsonResponse({ data: members, count: members.length })
    }
    if (url.includes(`${API_ROOT}/models`)) {
      return jsonResponse({ data: [] })
    }
    if (url.includes(`${API_ROOT}/search-tools/providers`)) {
      return jsonResponse([])
    }
    return jsonResponse(context)
  })

  return requests
}

function renderPage(
  url = `/workspaces/${WORKSPACE}`,
  workspaceId = WORKSPACE,
  // Whether the page is rendered under the switcher's selection, which makes
  // this workspace the selected one.
  { withSelection = false } = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <DeploymentProvider value={bootstrap()}>
        {withSelection ? (
          <SelectedWorkspaceProvider>
            <WorkspaceDetailPage workspaceId={workspaceId} />
          </SelectedWorkspaceProvider>
        ) : (
          <WorkspaceDetailPage workspaceId={workspaceId} />
        )}
      </DeploymentProvider>
    </QueryClientProvider>,
    { wrapper: withRouter({ url }) },
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("WorkspaceDetailPage", () => {
  it("names the workspace and opens on its settings", async () => {
    mockApi()
    renderPage()

    expect(
      await screen.findByRole("heading", { name: "Default Workspace" }),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "General" })).toHaveAttribute(
      "aria-pressed",
      "true",
    )
    expect(screen.getByLabelText("Name")).toHaveValue("Default Workspace")
    expect(
      await screen.findByRole("link", { name: "Workspaces" }),
    ).toHaveAttribute("href", "/workspaces")
  })

  it("leaves out the way to the Workspaces list for someone who may not open it", async () => {
    // A workspace's own admin who does not manage the organization opens this
    // page, but the list is an organization owner's or admin's.
    mockApi({
      context: organizationContext({
        role: "member",
        workspace_memberships: [
          { workspace_id: WORKSPACE, name: "Default Workspace", role: "admin" },
        ],
      }),
    })
    renderPage()

    // Save opens on an edit once the context says they manage this
    // workspace, which is the answer the link waits on too.
    await userEvent.type(await screen.findByLabelText("Name"), " 2")
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Save" })).toBeEnabled(),
    )
    expect(screen.queryByRole("link", { name: "Workspaces" })).toBeNull()
  })

  it("says a workspace it cannot find is not found", async () => {
    mockApi()
    renderPage(
      "/workspaces/99999999-9999-9999-9999-999999999999",
      "99999999-9999-9999-9999-999999999999",
    )

    expect(await screen.findByText("Workspace not found")).toBeInTheDocument()
  })

  it("renames a workspace through the update endpoint", async () => {
    const requests = mockApi()
    const user = userEvent.setup()
    renderPage()

    const name = await screen.findByLabelText("Name")
    await user.clear(name)
    await user.type(name, "Renamed")
    await user.click(screen.getByRole("button", { name: "Save" }))

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.url).toContain(`${API_ROOT}/workspaces/${WORKSPACE}`)
    expect(patch?.body).toEqual({ name: "Renamed", description: null })
  })

  it("holds Save until something changed", async () => {
    mockApi()
    const user = userEvent.setup()
    renderPage()

    const name = await screen.findByLabelText<HTMLInputElement>("Name")
    const saved = name.value
    const save = screen.getByRole("button", { name: "Save" })
    await user.type(name, "x")
    // Enabled once every other hold on Save has cleared.
    await waitFor(() => expect(save).toBeEnabled())

    await user.clear(name)
    await user.type(name, saved)
    expect(save).toBeDisabled()
  })

  it("confirms before removing a per-provider budget default", async () => {
    const requests = mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
      budgetDefaults: [
        workspaceBudgetDefault({
          id: "default-openai",
          budget_id: "bud-team",
          provider_key_id: "openai",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()

    await screen.findByText("Per-provider defaults")
    await user.click(
      await screen.findByRole("button", { name: "Remove default for openai" }),
    )

    const dialog = await screen.findByRole("alertdialog")
    expect(within(dialog).getByText(/openai fall back to/)).toBeVisible()
    expect(requests.some((request) => request.method === "DELETE")).toBe(false)

    await user.click(
      within(dialog).getByRole("button", { name: "Remove default" }),
    )

    const removed = requests.find((request) => request.method === "DELETE")
    expect(removed?.url).toContain("default-openai")
  })

  it("holds the per-provider add row for a caller who cannot manage the workspace", async () => {
    mockApi({
      context: organizationContext({ role: "member" }),
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
    })
    renderPage()

    await screen.findByText("Per-provider defaults")
    expect(
      await screen.findByRole("button", { name: / Provider$/ }),
    ).toBeDisabled()
    expect(screen.getByRole("button", { name: / Budget$/ })).toBeDisabled()
  })

  it.each([
    { role: "member" as const, canManage: false },
    { role: "owner" as const, canManage: true },
  ])(
    "lets the organization's $role delete session content: $canManage",
    async ({ role, canManage }) => {
      mockApi({ context: organizationContext({ role }) })
      renderPage()

      // The per-provider add row answers the same question, so it says the
      // context has arrived.
      await screen.findByText("Per-provider defaults")
      const remove = await screen.findByRole("button", {
        name: "Delete stored session content",
      })
      await waitFor(() =>
        expect(remove.hasAttribute("disabled")).toBe(!canManage),
      )
    },
  )

  it("reports a failed budget default read instead of showing no default", async () => {
    const requests = mockApi({ budgetDefaultsStatus: 503 })
    const user = userEvent.setup()
    renderPage()

    expect(
      await screen.findByText("The database is unavailable"),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /Default member budget/ }),
    ).toBeNull()
    expect(screen.queryByText("Per-provider defaults")).toBeNull()

    // A rename is still theirs, and writes no default.
    await user.type(screen.getByLabelText("Name"), " 2")
    await user.click(screen.getByRole("button", { name: "Save" }))

    expect(
      requests.filter((request) => request.method !== "GET"),
    ).toMatchObject([{ method: "PATCH" }])
  })

  it("takes no default budget until the stored one has been read", async () => {
    mockApi({ budgetDefaults: [workspaceBudgetDefault()] })
    const answer = vi.mocked(globalThis.fetch).getMockImplementation()
    let read = () => {}
    const reading = new Promise<void>((resolve) => {
      read = resolve
    })
    vi.mocked(globalThis.fetch).mockImplementation(async (input, init) => {
      if (String(input).includes("member-budget-policies")) await reading
      return (answer as typeof fetch)(input, init)
    })
    renderPage()

    const picker = await screen.findByRole("button", {
      name: /Default member budget/,
    })
    expect(picker).toBeDisabled()
    expect(screen.queryByText("Per-provider defaults")).toBeNull()
    read()
    await waitFor(() => expect(picker).toBeEnabled())
    expect(screen.getByText("Per-provider defaults")).toBeInTheDocument()
  })

  it("withholds the default-budget controls from a non-operator", async () => {
    const requests = mockApi({
      context: organizationContext({ deployment_operator: false }),
    })
    const user = userEvent.setup()
    renderPage()

    const name = await screen.findByLabelText("Name")
    expect(
      screen.queryByRole("button", { name: /Default member budget/ }),
    ).toBeNull()
    expect(screen.queryByText("Per-provider defaults")).toBeNull()

    // The rename is theirs to make, and saving does not touch the withheld
    // default: no delete for a "none" the caller never picked.
    await user.clear(name)
    await user.type(name, "Renamed")
    await user.click(screen.getByRole("button", { name: "Save" }))

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.body).toEqual({ name: "Renamed", description: null })
    const operatorOnly = [
      `${API_ROOT}/budgets`,
      `${API_ROOT}/providers`,
      "member-budget-policies",
    ]
    expect(
      requests.filter((request) =>
        operatorOnly.some((path) => request.url.includes(path)),
      ),
    ).toEqual([])
  })

  it("keeps the chosen tab in the URL", async () => {
    mockApi()
    const user = userEvent.setup()
    renderPage()

    await user.click(
      await screen.findByRole("button", { name: "Model & provider access" }),
    )

    expect(
      screen.getByRole("button", { name: "Model & provider access" }),
    ).toHaveAttribute("aria-pressed", "true")
    expect(screen.queryByLabelText("Name")).toBeNull()
  })

  describe("for the switcher's workspace", () => {
    const context = organizationContext({
      workspace_memberships: [
        { workspace_id: WORKSPACE, name: "Default Workspace", role: "owner" },
      ],
    })

    it.each([
      ["", "Default Workspace"],
      ["?tab=providers", "Model & provider access"],
    ])(
      "leaves its pages to the rail, titled for the page (%s)",
      async (search, title) => {
        mockApi({ context })
        renderPage(`/workspaces/${WORKSPACE}${search}`, WORKSPACE, {
          withSelection: true,
        })

        expect(
          await screen.findByRole("heading", { level: 1, name: title }),
        ).toBeInTheDocument()
        expect(screen.queryByRole("button", { name: "General" })).toBeNull()
        expect(screen.queryByRole("link", { name: "Workspaces" })).toBeNull()
      },
    )
  })

  it("names the access page once", async () => {
    const name = "Model & provider access"
    mockApi({
      context: organizationContext({
        workspace_memberships: [
          { workspace_id: WORKSPACE, name: "Default Workspace", role: "owner" },
        ],
      }),
    })
    renderPage(`/workspaces/${WORKSPACE}?tab=providers`, WORKSPACE, {
      withSelection: true,
    })

    expect(await screen.findByText("Restriction mode")).toBeInTheDocument()
    expect(screen.getAllByRole("heading", { name })).toHaveLength(1)
    expect(screen.getAllByRole("region", { name })).toHaveLength(1)
  })

  it("offers only its settings and its providers", async () => {
    mockApi()
    renderPage(`/workspaces/${WORKSPACE}?tab=providers`)

    expect(await screen.findByText("Google Gemini")).toBeInTheDocument()
    for (const name of ["Members", "Web search", "Code execution"]) {
      expect(screen.queryByRole("button", { name })).toBeNull()
    }
  })
})
