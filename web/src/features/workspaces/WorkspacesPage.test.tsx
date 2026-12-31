import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  Budget,
  OrganizationContext,
  OrganizationMember,
  Workspace,
  WorkspaceBudgetDefault,
  WorkspaceMember,
  WorkspaceProviderKeyOverride,
} from "@/client"
import { WorkspacesPage } from "@/features/workspaces/WorkspacesPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  budget,
  organizationContext,
  organizationMember,
  workspace,
  workspaceBudgetDefault,
  workspaceMember,
  workspaceProviderKeyOverride,
} from "@/tests/fixtures"
import { withRouter } from "@/tests/router"
import { getRowMenuItem, pressRowAction } from "@/tests/rowMenu"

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
    workspaces?: Workspace[]
    members?: WorkspaceMember[]
    orgMembers?: OrganizationMember[]
    budgets?: Budget[]
    // Keyed by workspace id, so a test can give one workspace a default and
    // leave another without one.
    budgetDefaults?: Record<string, WorkspaceBudgetDefault[]>
    /** This workspace's view of its organization's keys, keyed the same way. */
    providerKeys?: Record<string, WorkspaceProviderKeyOverride[]>
    /** A refusal for `POST ${API_ROOT}/workspaces`, for the error paths. */
    createRefusal?: { status: number; detail: string }
    /** Refuse the first default-budget `POST`, then accept the next. */
    refuseDefaultOnce?: boolean
    /** Refuse every workspace `DELETE`. */
    refuseDelete?: boolean
  } = {},
) {
  const context = opts.context ?? organizationContext()
  const list = opts.workspaces ?? [workspace()]
  const members = opts.members ?? [workspaceMember()]
  const orgMembers = opts.orgMembers ?? [organizationMember()]
  const budgets = opts.budgets ?? []
  const budgetDefaults = opts.budgetDefaults ?? {}
  const providerKeys = opts.providerKeys ?? {}
  const requests: Request[] = []
  let defaultRefused = false

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    requests.push({
      url,
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })

    if (url.includes("/members") && url.includes(`${API_ROOT}/workspaces/`)) {
      if (method === "GET") {
        return jsonResponse({ data: members, count: members.length })
      }
      return jsonResponse(members[0] ?? workspaceMember())
    }
    if (url.includes("provider-keys")) {
      if (url.includes(`${API_ROOT}/workspaces/`)) {
        const id = url.split(`${API_ROOT}/workspaces/`)[1]?.split("/")[0] ?? ""
        return jsonResponse({ data: providerKeys[id] ?? [] })
      }
      return jsonResponse({ data: [], count: 0 })
    }
    if (url.includes("member-budget-policies")) {
      if (method === "POST" && opts.refuseDefaultOnce && !defaultRefused) {
        defaultRefused = true
        return jsonResponse({ detail: "The database is unavailable" }, 503)
      }
      const id = url.split(`${API_ROOT}/workspaces/`)[1]?.split("/")[0] ?? ""
      const rows = budgetDefaults[id] ?? []
      return jsonResponse({ data: rows, count: rows.length })
    }
    if (url.includes(`${API_ROOT}/budgets`)) {
      return jsonResponse(budgets)
    }
    if (url.includes(`${API_ROOT}/workspaces`)) {
      if (method === "GET") {
        return jsonResponse({ data: list, count: list.length })
      }
      if (method === "DELETE") {
        return opts.refuseDelete
          ? jsonResponse({ detail: "The database is unavailable" }, 503)
          : jsonResponse({ message: "deleted" })
      }
      if (method === "POST" && opts.createRefusal) {
        return jsonResponse(
          { detail: opts.createRefusal.detail },
          opts.createRefusal.status,
        )
      }
      return jsonResponse(workspace({ name: "Created" }))
    }
    if (url.includes(`${API_ROOT}/organizations/me/members`)) {
      return jsonResponse({ data: orgMembers, count: orgMembers.length })
    }
    return jsonResponse(context)
  })

  return requests
}

function renderPage(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <DeploymentProvider value={bootstrap()}>{ui}</DeploymentProvider>
    </QueryClientProvider>,
    {
      // A workspace's name links to its own page, so the list needs a router.
      wrapper: withRouter({
        url: "/workspaces",
        routes: [
          { path: "/workspaces/$workspaceId", element: <p>Workspace page</p> },
        ],
      }),
    },
  )
}

const realMatchMedia = window.matchMedia

function stubPhone() {
  window.matchMedia = ((query: string) => ({
    matches: true,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as typeof window.matchMedia
}

afterEach(() => {
  vi.restoreAllMocks()
  window.matchMedia = realMatchMedia
})

const SECOND = "66666666-6666-6666-6666-666666666666"

describe("WorkspacesPage", () => {
  it("lists the organization's workspaces", async () => {
    mockApi({
      workspaces: [
        workspace({ name: "Production", description: "Live traffic" }),
      ],
    })
    renderPage(<WorkspacesPage />)

    expect(await screen.findByText("Production")).toBeInTheDocument()
    expect(screen.getByText("Live traffic")).toBeInTheDocument()
  })

  it("keeps Delete reachable on a phone", async () => {
    stubPhone()
    mockApi({
      workspaces: [
        workspace({ name: "Production" }),
        workspace({ id: SECOND, name: "Staging" }),
      ],
    })
    renderPage(<WorkspacesPage />)

    expect(await screen.findByText("Production")).toBeInTheDocument()
    expect(screen.queryByRole("grid")).not.toBeInTheDocument()
    expect(
      await getRowMenuItem(userEvent.setup(), "Delete…"),
    ).toBeInTheDocument()
  })

  it("creates a workspace with a name and a description", async () => {
    const requests = mockApi({})
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.type(screen.getByLabelText("Name"), "Research")
    await user.type(
      screen.getByLabelText("Description (optional)"),
      "Experiments",
    )
    // The header action hides itself while the form is open, so the only
    // button left with this name is the form's own submit.
    await user.click(screen.getByRole("button", { name: "Create workspace" }))

    const post = requests.find((request) => request.method === "POST")
    expect(post?.url).toContain(`${API_ROOT}/workspaces`)
    expect(post?.body).toEqual({
      name: "Research",
      description: "Experiments",
    })
  })

  // `.otari-bleed` sizes off `<main>`, so the form must have no band ancestor
  // to work in the scope switcher's modal; jsdom renders the fields either way.
  it("opens the create form in the dialog rather than as a band of the page", async () => {
    mockApi({})
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )

    const dialog = await screen.findByRole("dialog", { name: "New workspace" })
    expect(within(dialog).getByLabelText("Name")).toBeInTheDocument()
    expect(
      screen.getByLabelText("Name").closest("section.otari-bleed"),
    ).toBeNull()
  })

  it("offers a fresh draft on each open of the create dialog", async () => {
    // Reset on the way in, not on the way out: the dialog keeps its content
    // while it animates out, so clearing on close blanks the body in front of
    // the operator. The page keys the form on an open counter instead.
    mockApi({})
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.type(screen.getByLabelText("Name"), "half-typed")

    // Out through the guard, which is the only way out of a dirty form.
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Discard" }))

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    expect(screen.getByLabelText("Name")).toHaveValue("")
  })

  it("keeps the empty state under the dialog, so focus has somewhere to return", async () => {
    // The empty state used to unmount while the form was open, which was right
    // for a band on the page and wrong for a dialog over it: it takes away the
    // node react-aria stored, and closing drops focus to `<body>` where the
    // next Tab starts at the top of the document.
    mockApi({ workspaces: [] })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    const trigger = await screen.findByRole("button", {
      name: "Create a workspace",
    })
    await user.click(trigger)
    await screen.findByRole("dialog", { name: "New workspace" })

    expect(screen.getByText("No workspaces yet")).toBeInTheDocument()
    // Nothing typed, so Escape closes rather than arming the guard.
    await user.keyboard("{Escape}")
    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("names a workspace with no default budget as having none", async () => {
    mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )

    expect(
      screen.getByRole("button", { name: /Default member budget/ }),
    ).toHaveTextContent("No default")
  })

  it("guards a chosen default budget on the way out, with nothing typed", async () => {
    // The guard reads one snapshot of the whole draft, so it sees the fields
    // nobody remembered to list. It used to read the name and the description
    // only: pick a budget, press Escape, and the choice went with no warning.
    mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.click(
      screen.getByRole("button", { name: /Default member budget/ }),
    )
    await user.click(
      await screen.findByRole("option", { name: /Team standard/ }),
    )

    // Through Cancel rather than Escape: in jsdom focus lands on `<body>` after
    // picking from a `Select`, so a keystroke reaches nothing.
    await user.click(screen.getByRole("button", { name: "Cancel" }))

    expect(
      await screen.findByRole("button", { name: "Discard" }),
    ).toBeInTheDocument()
    // Behind the guard rather than gone, so Keep editing returns to the choice.
    await user.click(screen.getByRole("button", { name: "Keep editing" }))
    expect(
      screen.getByRole("button", { name: /Default member budget/ }),
    ).toHaveTextContent("Team standard")
  })

  it("offers an unnamed budget by what it caps, and tells two of them apart", async () => {
    mockApi({
      budgets: [
        budget({
          budget_id: "04f2f38a-1111-1111-1111-111111111111",
          name: null,
          max_budget: 50,
          budget_duration_sec: null,
          reset_alignment: "calendar_month",
        }),
        budget({
          budget_id: "9b71c0de-2222-2222-2222-222222222222",
          name: null,
          max_budget: 50,
          budget_duration_sec: null,
          reset_alignment: "calendar_month",
        }),
        budget({
          budget_id: "c0ffee00-3333-3333-3333-333333333333",
          name: null,
          max_budget: 500,
          budget_duration_sec: null,
          reset_alignment: "calendar_month",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.click(
      screen.getByRole("button", { name: /Default member budget/ }),
    )

    // The two that cap the same figure carry their ids; the one that does not
    // needs no qualifier.
    expect(
      await screen.findByRole("option", { name: "$50.00 / month (04f2f38a)" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("option", { name: "$50.00 / month (9b71c0de)" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("option", { name: "$500.00 / month" }),
    ).toBeInTheDocument()
  })

  it("puts a refused create on the name that caused it, not in a banner", async () => {
    // A banner above the form resizes whatever frames it, and every way this
    // endpoint refuses is about the name: taken, empty, too long.
    mockApi({
      createRefusal: {
        status: 409,
        detail: "A workspace named 'test' already exists in this organization",
      },
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.type(screen.getByLabelText("Name"), "test")
    await user.click(screen.getByRole("button", { name: "Create workspace" }))

    const input = await screen.findByLabelText("Name")
    expect(input).toHaveAttribute("aria-invalid", "true")
    expect(await screen.findByText(/already exists/)).toBeInTheDocument()
    // The description it replaced, rather than a row added below it: the two
    // together would grow the form by a line.
    expect(screen.queryByText(/You become its owner/)).toBeNull()

    // Editing the name retires the refusal it produced, so the field is not
    // still red while the correction is being typed.
    await user.type(input, "2")
    expect(input).not.toHaveAttribute("aria-invalid", "true")
    expect(screen.getByText(/You become its owner/)).toBeInTheDocument()
  })

  it("keeps a failure the name cannot fix off the name", async () => {
    // A 500 or a dropped connection is not something the operator can retype
    // their way out of, so reddening the field would tell them (and assistive
    // tech) that the name was the problem.
    mockApi({
      createRefusal: { status: 500, detail: "Internal server error" },
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.type(screen.getByLabelText("Name"), "test")
    await user.click(screen.getByRole("button", { name: "Create workspace" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(/server error/i)
    expect(screen.getByLabelText("Name")).not.toHaveAttribute(
      "aria-invalid",
      "true",
    )
    // The field keeps its own description rather than borrowing the failure.
    expect(screen.getByText(/You become its owner/)).toBeInTheDocument()
  })

  it("retries only the default budget once the workspace exists", async () => {
    const requests = mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
      refuseDefaultOnce: true,
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.type(within(dialog).getByLabelText("Name"), "Research")
    await user.click(
      within(dialog).getByRole("button", { name: /Default member budget/ }),
    )
    await user.click(
      await screen.findByRole("option", { name: /Team standard/ }),
    )
    const submit = within(dialog).getByRole("button", {
      name: "Create workspace",
    })
    await user.click(submit)

    expect(await within(dialog).findByRole("alert")).toBeInTheDocument()
    expect(within(dialog).getByLabelText("Name")).toBeDisabled()
    expect(
      within(dialog).getByLabelText("Description (optional)"),
    ).toBeDisabled()
    await user.click(submit)
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    )

    const posts = requests.filter((request) => request.method === "POST")
    expect(posts.map((request) => request.url)).toEqual([
      `${API_ROOT}/workspaces`,
      expect.stringContaining("member-budget-policies"),
      expect.stringContaining("member-budget-policies"),
    ])
    expect(posts[2]).toEqual(posts[1])
  })

  it("still retries the budget when the name was cleared during the create", async () => {
    const requests = mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
      refuseDefaultOnce: true,
    })
    const answer = vi.mocked(globalThis.fetch).getMockImplementation()
    let create = () => {}
    const creating = new Promise<void>((resolve) => {
      create = resolve
    })
    vi.mocked(globalThis.fetch).mockImplementation(async (input, init) => {
      if (init?.method === "POST" && String(input).endsWith("/workspaces"))
        await creating
      return (answer as typeof fetch)(input, init)
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    const dialog = await screen.findByRole("dialog")
    const name = within(dialog).getByLabelText("Name")
    await user.type(name, "Research")
    await user.click(
      within(dialog).getByRole("button", { name: /Default member budget/ }),
    )
    await user.click(
      await screen.findByRole("option", { name: /Team standard/ }),
    )
    const submit = within(dialog).getByRole("button", {
      name: "Create workspace",
    })
    await user.click(submit)
    await user.clear(name)
    await user.tab()
    create()

    expect(await within(dialog).findByRole("alert")).toBeInTheDocument()
    expect(name).not.toHaveValue("")
    await user.click(submit)
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    )
    expect(
      requests.filter((request) => request.method === "POST"),
    ).toHaveLength(3)
  })

  it("moves focus to the budget when it fails after Enter", async () => {
    mockApi({
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
      refuseDefaultOnce: true,
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    const dialog = await screen.findByRole("dialog")
    const picker = within(dialog).getByRole("button", {
      name: /Default member budget/,
    })
    await user.click(picker)
    await user.click(
      await screen.findByRole("option", { name: /Team standard/ }),
    )
    await user.type(within(dialog).getByLabelText("Name"), "Research{Enter}")

    expect(await within(dialog).findByRole("alert")).toBeInTheDocument()
    await waitFor(() => expect(picker).toHaveFocus())
  })

  it("confirms before deleting a workspace", async () => {
    // Two, because the last workspace cannot be deleted and its button says so.
    const requests = mockApi({
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await screen.findByText("Bravo")
    await pressRowAction(user, "Delete…")
    await user.click(screen.getByRole("button", { name: "Delete workspace" }))

    const remove = requests.find((request) => request.method === "DELETE")
    expect(remove?.url).toContain(
      `${API_ROOT}/workspaces/44444444-4444-4444-4444-444444444444`,
    )
  })

  it("drops one workspace's delete error before asking about another", async () => {
    mockApi({
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      refuseDelete: true,
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await screen.findByText("Bravo")
    await pressRowAction(user, "Delete…")
    const first = await screen.findByRole("alertdialog")
    await user.click(
      within(first).getByRole("button", { name: "Delete workspace" }),
    )
    expect(await within(first).findByRole("alert")).toBeInTheDocument()
    await user.click(within(first).getByRole("button", { name: "Cancel" }))
    await waitFor(() =>
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument(),
    )

    await pressRowAction(
      user,
      "Delete…",
      screen.getByRole("row", { name: /Bravo/ }),
    )

    const second = await screen.findByRole("alertdialog")
    expect(second).toHaveTextContent("Bravo")
    expect(within(second).queryByRole("alert")).not.toBeInTheDocument()
  })

  it("refuses to offer the last workspace's deletion, and says why", async () => {
    // The server keeps every organization on at least one workspace, and first
    // boot is that state, so an enabled button here is one that always 400s.
    mockApi({})
    renderPage(<WorkspacesPage />)

    const remove = await getRowMenuItem(
      userEvent.setup(),
      /^Delete….*keeps at least one workspace/,
    )
    expect(remove).toHaveAttribute("aria-disabled", "true")
  })

  it("denies a non-manager every write control on this page", async () => {
    // Two workspaces, so the Delete button is about the caller's role rather
    // than about the last-workspace rule. The roster's own controls are the
    // members page's business now.
    mockApi({
      context: organizationContext({ role: "viewer" }),
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
    })
    renderPage(<WorkspacesPage />)

    await screen.findByText("Default Workspace")
    expect(
      screen.queryByRole("button", { name: "Create workspace" }),
    ).toBeNull()
    expect(await getRowMenuItem(userEvent.setup(), /^Delete…/)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
  })

  it("links each workspace's name to its own page", async () => {
    mockApi({})
    renderPage(<WorkspacesPage />)

    expect(
      await screen.findByRole("link", { name: "Default Workspace" }),
    ).toHaveAttribute(
      "href",
      "/workspaces/44444444-4444-4444-4444-444444444444",
    )
  })

  it("names the budget each workspace hands to its members", async () => {
    // The other half of the field on the edit form: a workspace's default is
    // readable from the list without opening it, and mirrors the budgets page's
    // own "Default for" column.
    mockApi({
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      budgets: [budget({ budget_id: "bud-team", name: "Team standard" })],
      budgetDefaults: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceBudgetDefault({ budget_id: "bud-team" }),
        ],
      },
    })
    renderPage(<WorkspacesPage />)

    // Awaited, not read synchronously: the defaults are a fan-out over the
    // workspaces, so they land after the list the row itself comes from.
    const chip = await screen.findByText("Team standard")
    expect(chip.closest("tr")).toContainElement(
      await screen.findByText("Default Workspace"),
    )

    // Bravo has none, which reads as "None" rather than as an empty cell.
    const bravo = (await screen.findByText("Bravo")).closest("tr")!
    expect(within(bravo).getByText("None")).toBeInTheDocument()
  })

  it("withholds the budget column and its reads from a non-operator admin", async () => {
    const requests = mockApi({
      context: organizationContext({ deployment_operator: false }),
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      budgetDefaults: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceBudgetDefault({ budget_id: "bud-team" }),
        ],
      },
    })
    renderPage(<WorkspacesPage />)

    await screen.findByText("Bravo")
    expect(screen.queryByText("Default member budget")).toBeNull()
    expect(
      requests.some((request) => request.url.includes(`${API_ROOT}/budgets`)),
    ).toBe(false)
    expect(
      requests.some((request) =>
        request.url.includes("member-budget-policies"),
      ),
    ).toBe(false)
  })

  it("offers a non-operator no default-budget picker on the create form", async () => {
    const requests = mockApi({
      context: organizationContext({ deployment_operator: false }),
    })
    const user = userEvent.setup()
    renderPage(<WorkspacesPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create workspace" }),
    )
    await user.type(screen.getByLabelText("Name"), "Research")
    expect(
      screen.queryByRole("button", { name: /Default member budget/ }),
    ).toBeNull()
    await user.click(screen.getByRole("button", { name: "Create workspace" }))

    // The create itself is theirs to make; only the picker is withheld.
    const post = requests.find((request) => request.method === "POST")
    expect(post?.body).toEqual({ name: "Research", description: null })
    expect(
      requests.some((request) => request.url.includes(`${API_ROOT}/budgets`)),
    ).toBe(false)
  })

  it("counts a workspace's departures on the list", async () => {
    mockApi({
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      providerKeys: {
        [SECOND]: [
          workspaceProviderKeyOverride({ allowed_models: ["gpt-4o"] }),
          workspaceProviderKeyOverride({
            org_provider_key_id: "88888888-8888-8888-8888-888888888888",
            disabled: true,
          }),
        ],
      },
    })
    renderPage(<WorkspacesPage />)

    const row = (await screen.findByText("Bravo")).closest("tr")
    expect(row).not.toBeNull()
    expect(
      within(row as HTMLElement).getByText("1 narrowed, 1 never used"),
    ).toBeInTheDocument()
  })

  it("shows no provider-key column where the organization holds no keys", async () => {
    // The usual state when the organization holds no provider keys of its own,
    // so the column would be a header over blank cells.
    mockApi()
    renderPage(<WorkspacesPage />)

    await screen.findByText("Default Workspace")
    expect(
      screen.queryByRole("columnheader", { name: "Provider keys" }),
    ).toBeNull()
  })

  it("stops fanning out across a tenant with many workspaces", async () => {
    // The column costs one read per workspace and the list walk above it is
    // bounded only at 100k, so past a sane count the column is dropped rather
    // than fetched.
    const many = Array.from({ length: 26 }, (_, i) =>
      workspace({
        id: `00000000-0000-0000-0000-${String(i).padStart(12, "0")}`,
        name: `Workspace ${i}`,
      }),
    )
    const requests = mockApi({ workspaces: many })
    renderPage(<WorkspacesPage />)

    await screen.findByText("Workspace 25")
    expect(
      screen.queryByRole("columnheader", { name: "Provider keys" }),
    ).toBeNull()
    expect(
      requests.filter((request) => request.url.includes("provider-keys")),
    ).toEqual([])
  })

  it("says a workspace that departs from nothing inherits every key", async () => {
    // Distinct from the empty cell an organization holding no keys gets: this
    // workspace could depart and has not.
    mockApi({
      providerKeys: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceProviderKeyOverride(),
        ],
      },
    })
    renderPage(<WorkspacesPage />)

    expect(await screen.findByText("Inherits all")).toBeInTheDocument()
  })

  it("keeps the provider keys and their reads away from a member", async () => {
    // The list reads no key on a member's behalf. The gateway agrees on the
    // writes (`require_workspace_management_access`) and refuses the
    // organization's key list to anyone who does not manage the organization.
    const requests = mockApi({
      context: organizationContext({ role: "member" }),
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
    })
    renderPage(<WorkspacesPage />)

    await screen.findByText("Bravo")
    expect(screen.queryByText("Provider keys")).toBeNull()
    expect(
      requests.filter((request) => request.url.includes("provider-keys")),
    ).toEqual([])
  })
})
