import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type {
  OrganizationMember,
  OrganizationSpendCeiling,
  WorkspaceBudgetDefault,
} from "@/client"
import { WorkspaceDefaultLimit } from "@/features/spend/WorkspaceDefaultLimit"
import { useAllSpendCeilings } from "@/shared/api/budgets"
import { API_ROOT } from "@/shared/api/client"
import { useOrganizationMembers } from "@/shared/api/organizations"
import {
  organizationContext,
  organizationMember,
  organizationSpendCeiling,
  workspaceBudgetDefault,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"
import { pickOption, selectTrigger } from "@/tests/select"

const WORKSPACE = "w-platform"

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

/**
 * An owner in Platform. `defaults` is the workspace's per-person defaults:
 * a list, `"failed"` for a 500, or `"pending"` for a read that never answers.
 * `failDefaultCreate` refuses the write that points the default at a budget;
 * `budgetInUse` refuses a budget delete as the server does while ceilings
 * still hold it. A listed default follows its budget's amount, as the server
 * reads it through the budget, and a default made here is listed after. Every
 * write is in `writes`; `requests` is every request, reads too, in order.
 */
function mockApi({
  defaults,
  failDefaultCreate = false,
  budgetInUse = false,
  refusedRemoval,
  others,
}: {
  defaults: WorkspaceBudgetDefault[] | "failed" | "pending"
  failDefaultCreate?: boolean
  budgetInUse?: boolean
  /** Refuses a default's removal, once this settles. */
  refusedRemoval?: Promise<void>
  /** The organization beyond Platform: its workspaces, their defaults, its ceilings and roster. */
  others?: {
    workspaces: { id: string; name: string }[]
    defaults: Record<string, WorkspaceBudgetDefault[]>
    ceilings: OrganizationSpendCeiling[]
    members: OrganizationMember[]
  }
}) {
  const writes: string[] = []
  const requests: string[] = []
  let listed = Array.isArray(defaults) ? [...defaults] : defaults
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    const path = url.replace(API_ROOT, "").split("?")[0]
    requests.push(`${method} ${path}`)
    if (method !== "GET") {
      writes.push(`${method} ${path}`)
      const body = init?.body ? JSON.parse(String(init.body)) : {}
      if (path === "/organizations/me/budgets") {
        return json({ budget_id: "budget-new" }, 201)
      }
      if (
        method === "PATCH" &&
        path.startsWith("/organizations/me/budgets/") &&
        Array.isArray(listed)
      ) {
        const budgetId = path.split("/").pop()
        listed = listed.map((one) =>
          one.budget_id === budgetId
            ? { ...one, max_budget: body.max_budget }
            : one,
        )
      }
      if (
        method === "DELETE" &&
        path.startsWith("/organizations/me/budgets/") &&
        budgetInUse
      ) {
        return json({ detail: "The budget still holds 3 ceilings" }, 409)
      }
      if (method === "DELETE" && refusedRemoval) {
        await refusedRemoval
        return json({ detail: "Removal refused" }, 400)
      }
      if (path.endsWith("/member-budget-policies")) {
        if (failDefaultCreate) {
          return json({ detail: "Defaults are unavailable" }, 500)
        }
        if (method === "POST" && Array.isArray(listed)) {
          listed = [
            ...listed,
            workspaceBudgetDefault({
              workspace_id: WORKSPACE,
              budget_id: body.budget_id,
              max_budget: 25,
              reset_alignment: "calendar_month",
              budget_duration_sec: null,
            }),
          ]
        }
      }
      return json({ message: "ok" })
    }
    if (path === "/organizations/me") {
      return json(
        organizationContext({
          deployment_operator: false,
          workspace_memberships: [
            { workspace_id: WORKSPACE, name: "Platform", role: "owner" },
          ],
        }),
      )
    }
    const elsewhere = /^\/workspaces\/([^/]+)\/member-budget-policies$/.exec(
      path,
    )?.[1]
    if (others && elsewhere && elsewhere !== WORKSPACE) {
      const rows = others.defaults[elsewhere] ?? []
      return json({ data: rows, count: rows.length })
    }
    if (path === "/workspaces") {
      const rows = [
        { id: WORKSPACE, name: "Platform" },
        ...(others?.workspaces ?? []),
      ]
      return json({ data: rows, count: rows.length })
    }
    if (others && path === "/organizations/me/spend-ceilings") {
      return json({ data: others.ceilings, count: others.ceilings.length })
    }
    if (others && path === "/organizations/me/members") {
      return json({ data: others.members, count: others.members.length })
    }
    if (path.endsWith("/member-budget-policies")) {
      if (listed === "pending") return new Promise<Response>(() => {})
      if (listed === "failed") {
        return json({ detail: "Defaults are unavailable" }, 500)
      }
      return json({ data: listed, count: listed.length })
    }
    if (
      path === "/organizations/me/spend-ceilings" ||
      path === "/organizations/me/members"
    ) {
      return json({ data: [], count: 0 })
    }
    return json([])
  })
  return { writes, requests }
}

/** The people rows' read beside the line, as Home's People cut holds it. */
function CeilingsReader() {
  useAllSpendCeilings()
  return null
}

/** The people list beside the line, which carries each person's limit. */
function MembersReader() {
  useOrganizationMembers()
  return null
}

async function renderLimit(workspaces = [{ id: WORKSPACE, name: "Platform" }]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  await renderWithRouter(
    <QueryClientProvider client={client}>
      <WorkspaceDefaultLimit workspaces={workspaces} />
      <CeilingsReader />
      <MembersReader />
    </QueryClientProvider>,
  )
  return userEvent.setup()
}

const weekly = workspaceBudgetDefault({
  workspace_id: WORKSPACE,
  max_budget: 40,
  reset_alignment: "calendar_week",
  budget_duration_sec: null,
})

describe("WorkspaceDefaultLimit", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("reads a $0 default as a limit of $0, not as none", async () => {
    mockApi({
      defaults: [
        workspaceBudgetDefault({
          workspace_id: WORKSPACE,
          max_budget: 0,
          reset_alignment: "calendar_month",
          budget_duration_sec: null,
        }),
      ],
    })
    await renderLimit()
    expect(
      await screen.findByText(
        /^Organization owners and admins have the limit only where/,
      ),
    ).toBeVisible()
    expect(await screen.findByText("$0.00 a month")).toBeVisible()
  })

  it("reports a defaults list it could not read, and offers nothing to set", async () => {
    mockApi({ defaults: "failed" })
    await renderLimit()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Defaults are unavailable",
    )
    expect(
      screen.queryByRole("button", { name: "Set default limit" }),
    ).toBeNull()
  })

  it("offers nothing to set while the list is still being read", async () => {
    mockApi({ defaults: "pending" })
    await renderLimit()
    expect(await screen.findByText("…")).toBeVisible()
    expect(
      screen.queryByRole("button", { name: "Set default limit" }),
    ).toBeNull()
  })

  it("deletes the budget it made when the default cannot point at it", async () => {
    const { writes } = mockApi({ defaults: [], failDefaultCreate: true })
    const user = await renderLimit()
    await user.click(
      await screen.findByRole("button", {
        name: "Set default limit",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByLabelText("Monthly spend limit, in dollars"),
      "25",
    )
    await user.click(within(dialog).getByRole("button", { name: "Save limit" }))

    await waitFor(() =>
      expect(writes).toEqual([
        "POST /organizations/me/budgets",
        `POST /workspaces/${WORKSPACE}/member-budget-policies`,
        "DELETE /organizations/me/budgets/budget-new",
      ]),
    )
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "Defaults are unavailable",
    )
  })

  it("keeps a budget the people it reached still use, and reports no error", async () => {
    const { writes } = mockApi({ defaults: [weekly], budgetInUse: true })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Remove default limit…" }),
    )
    const confirm = await screen.findByRole("alertdialog")
    expect(confirm).toHaveTextContent("Remove Platform’s default limit?")
    expect(confirm).toHaveTextContent(
      "People added to Platform from now on will not get it. Everyone added so far keeps the limit they have now.",
    )
    await user.click(
      within(confirm).getByRole("button", { name: "Remove default limit" }),
    )
    await waitFor(() =>
      expect(writes).toEqual([
        `DELETE /workspaces/${WORKSPACE}/member-budget-policies/${weekly.id}`,
        `DELETE /organizations/me/budgets/${weekly.budget_id}`,
      ]),
    )
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("says who the default reaches: each person added to the workspace", async () => {
    mockApi({ defaults: [weekly] })
    const user = await renderLimit()
    expect(
      await screen.findByText(
        "Default limit for each person added to Platform",
      ),
    ).toBeVisible()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    expect(
      await screen.findByRole("dialog", {
        name: "Default limit for each person added to Platform",
      }),
    ).toHaveTextContent(
      "Each person gets the full amount, people added later included.",
    )
  })

  it("keeps the picker where the picked workspace's default cannot be read", async () => {
    mockApi({ defaults: "failed" })
    const user = await renderLimit([
      { id: WORKSPACE, name: "Platform" },
      { id: "w-data", name: "Data" },
    ])
    expect(screen.queryByRole("alert")).toBeNull()
    await pickOption(user, "Workspace whose default limit to show", "Platform")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Defaults are unavailable",
    )
    expect(
      selectTrigger("Workspace whose default limit to show"),
    ).toHaveTextContent("Platform")
    expect(
      screen.queryByRole("button", { name: "Set default limit" }),
    ).toBeNull()
  })

  it("keeps a refused removal with its workspace", async () => {
    mockApi({ defaults: [weekly], refusedRemoval: Promise.resolve() })
    const user = await renderLimit([
      { id: WORKSPACE, name: "Platform" },
      { id: "w-data", name: "Data" },
    ])
    await pickOption(user, "Workspace whose default limit to show", "Platform")
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Remove default limit…" }),
    )
    const confirm = await screen.findByRole("alertdialog")
    await user.click(
      within(confirm).getByRole("button", { name: "Remove default limit" }),
    )
    expect(await within(confirm).findByText("Removal refused")).toBeVisible()
    await user.click(within(confirm).getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    expect(screen.getByText("Removal refused")).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    expect(
      within(await screen.findByRole("dialog")).queryByText("Removal refused"),
    ).toBeNull()
    await user.keyboard("{Escape}")
    await pickOption(user, "Workspace whose default limit to show", "Data")
    expect(screen.queryByText("Removal refused")).toBeNull()
  })

  it("names the other workspaces a shared budget changes, before saving", async () => {
    const support = { id: "w-support", name: "Support" }
    const data = { id: "w-data", name: "Data" }
    const { writes } = mockApi({
      defaults: [weekly],
      others: {
        workspaces: [support, data],
        // Support hands out the same budget; Data caps one person with it.
        defaults: {
          [support.id]: [
            workspaceBudgetDefault({
              workspace_id: support.id,
              budget_id: weekly.budget_id,
            }),
          ],
        },
        ceilings: [
          organizationSpendCeiling({
            scope_type: "workspace_member",
            scope_id: "wei-in-data",
            budget_id: weekly.budget_id,
          }),
        ],
        members: [
          organizationMember({
            workspaces: [
              {
                workspace_id: data.id,
                workspace_member_id: "wei-in-data",
                workspace_name: data.name,
                role: "member",
              },
            ],
          }),
        ],
      },
    })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(
      await within(dialog).findByText(
        "This budget is also the limit in Data and Support. Saving changes those limits too.",
      ),
    ).toBeVisible()
    const amount = within(dialog).getByLabelText("Spend limit, in dollars")
    await user.clear(amount)
    await user.type(amount, "55")
    await user.click(
      within(dialog).getByRole("button", { name: "Update shared budget" }),
    )
    await waitFor(() =>
      expect(writes).toEqual([
        `PATCH /organizations/me/budgets/${weekly.budget_id}`,
      ]),
    )
  })

  it("says nothing more where the budget is this workspace's alone", async () => {
    mockApi({
      defaults: [weekly],
      others: { workspaces: [], defaults: {}, ceilings: [], members: [] },
    })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    const amount = within(dialog).getByLabelText("Spend limit, in dollars")
    await user.clear(amount)
    await user.type(amount, "55")
    await waitFor(() =>
      expect(
        within(dialog).getByRole("button", { name: "Save limit" }),
      ).toBeEnabled(),
    )
    expect(within(dialog).queryByText(/This budget/)).toBeNull()
  })

  it("shows the new amount in the row once the default is changed", async () => {
    const { requests } = mockApi({ defaults: [weekly] })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    const amount = within(dialog).getByLabelText("Spend limit, in dollars")
    await user.clear(amount)
    await user.type(amount, "55")
    await user.click(within(dialog).getByRole("button", { name: "Save limit" }))

    expect(await screen.findByText("$55.00 a week")).toBeVisible()
    expect(screen.queryByText("$40.00 a week")).toBeNull()
    const reads = requests.filter(
      (request) =>
        request === `GET /workspaces/${WORKSPACE}/member-budget-policies`,
    )
    // One read for the row and one for the dialog are not enough: the budget
    // the row holds is unchanged by them, so it is read again after the save.
    expect(reads.length).toBeGreaterThan(2)
  })

  it("closes the editor rather than move it when its workspace leaves the list", async () => {
    const { writes } = mockApi({ defaults: [weekly] })
    const both = [
      { id: WORKSPACE, name: "Platform" },
      { id: "w-data", name: "Data" },
    ]
    let setWorkspaces: (next: typeof both) => void = () => {}
    function Harness() {
      const [workspaces, set] = useState(both)
      setWorkspaces = set
      return <WorkspaceDefaultLimit workspaces={workspaces} />
    }
    await renderWithRouter(
      <QueryClientProvider client={new QueryClient()}>
        <Harness />
      </QueryClientProvider>,
    )
    const user = userEvent.setup()
    await pickOption(user, "Workspace whose default limit to show", "Platform")
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const name = /^Default limit for each person added to/
    await screen.findByRole("dialog", { name })

    act(() => setWorkspaces(both.slice(1)))
    expect(
      await screen.findByText("Default limit for each person added to Data"),
    ).toBeInTheDocument()
    await screen.findByText("$40.00 a week")
    expect(screen.queryByRole("dialog", { name })).toBeNull()
    expect(writes).toEqual([])
  })

  it("closes the removal rather than move it when its workspace leaves the list", async () => {
    const { writes } = mockApi({ defaults: [weekly] })
    const both = [
      { id: WORKSPACE, name: "Platform" },
      { id: "w-data", name: "Data" },
    ]
    let setWorkspaces: (next: typeof both) => void = () => {}
    function Harness() {
      const [workspaces, set] = useState(both)
      setWorkspaces = set
      return <WorkspaceDefaultLimit workspaces={workspaces} />
    }
    await renderWithRouter(
      <QueryClientProvider client={new QueryClient()}>
        <Harness />
      </QueryClientProvider>,
    )
    const user = userEvent.setup()
    await pickOption(user, "Workspace whose default limit to show", "Platform")
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Remove default limit…" }),
    )
    await screen.findByRole("alertdialog")

    act(() => setWorkspaces(both.slice(1)))
    expect(
      await screen.findByText("Default limit for each person added to Data"),
    ).toBeInTheDocument()
    await screen.findByText("$40.00 a week")
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    expect(writes).toEqual([])
  })

  it("opens an existing default on its own period, not on a month", async () => {
    mockApi({ defaults: [weekly] })
    const user = await renderLimit()
    expect(await screen.findByText("$40.00 a week")).toBeVisible()
    // A row's actions fold into one menu at the test's viewport width.
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(
      within(dialog).queryByLabelText("Monthly spend limit, in dollars"),
    ).toBeNull()
    expect(
      within(dialog).getByLabelText("Spend limit, in dollars"),
    ).toHaveValue("40")
    expect(
      within(dialog).getByText(
        "A request that would take a person past the limit is refused until their week resets, and the refusal shows in Traces.",
      ),
    ).toBeVisible()
  })

  it("shows the new amount on the line and in the dialog once it changes", async () => {
    mockApi({ defaults: [weekly] })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    const amount = within(dialog).getByLabelText("Spend limit, in dollars")
    await user.clear(amount)
    await user.type(amount, "55")
    await user.click(within(dialog).getByRole("button", { name: "Save limit" }))

    expect(await screen.findByText("$55.00 a week")).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    expect(
      within(await screen.findByRole("dialog")).getByLabelText(
        "Spend limit, in dollars",
      ),
    ).toHaveValue("55")
  })

  it("reads the limits a new default gives everyone once the default exists", async () => {
    const { requests } = mockApi({ defaults: [] })
    const user = await renderLimit()
    await user.click(
      await screen.findByRole("button", {
        name: "Set default limit",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByLabelText("Monthly spend limit, in dollars"),
      "25",
    )
    await user.click(within(dialog).getByRole("button", { name: "Save limit" }))

    expect(await screen.findByText("$25.00 a month")).toBeVisible()
    // The server caps everyone already in the workspace when the default is
    // made, so the people rows' ceilings are read again after that write, not
    // only after the budget's.
    const made = requests.indexOf(
      `POST /workspaces/${WORKSPACE}/member-budget-policies`,
    )
    expect(made).toBeGreaterThan(-1)
    await waitFor(() =>
      expect(
        requests.lastIndexOf("GET /organizations/me/spend-ceilings"),
      ).toBeGreaterThan(made),
    )
  })

  it("reads the people list again once a default's amount changes", async () => {
    const { requests } = mockApi({ defaults: [weekly] })
    const user = await renderLimit()
    await screen.findByText("$40.00 a week")
    await user.click(screen.getByRole("button", { name: "Row actions" }))
    await user.click(
      await screen.findByRole("menuitem", { name: "Change spend limit…" }),
    )
    const dialog = await screen.findByRole("dialog")
    const amount = within(dialog).getByLabelText("Spend limit, in dollars")
    await user.clear(amount)
    await user.type(amount, "100")
    await user.click(within(dialog).getByRole("button", { name: "Save limit" }))

    expect(await screen.findByText("$100.00 a week")).toBeVisible()
    // Each person's limit in the list is read through the default's budget.
    const changed = requests.indexOf(
      `PATCH /organizations/me/budgets/${weekly.budget_id}`,
    )
    expect(changed).toBeGreaterThan(-1)
    await waitFor(() =>
      expect(
        requests.lastIndexOf("GET /organizations/me/members"),
      ).toBeGreaterThan(changed),
    )
  })
})
