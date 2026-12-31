import {
  onlineManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { Budget, BudgetResetLog, User } from "@/client"
import { DeploymentBudgetsPage } from "@/features/budgets/DeploymentBudgetsPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import {
  findRowMenuItem,
  getRowMenuItem,
  pressRowAction,
} from "@/tests/rowMenu"

function testUser(user_id: string): User {
  return {
    user_id,
    alias: null,
    spend: 0,
    reserved: 0,
    current_tokens: 0,
    reserved_tokens: 0,
    current_requests: 0,
    reserved_requests: 0,
    budget_id: null,
    allowed_models: null,
    allowed_tools: null,
    budget_started_at: null,
    next_budget_reset_at: null,
    blocked: false,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    metadata: {},
  }
}

function budget(overrides: Partial<Budget> = {}): Budget {
  return {
    budget_id: "11111111-2222-3333-4444-555555555555",
    organization_id: null,
    name: null,
    max_budget: 100,
    token_limit: null,
    request_limit: null,
    reset_alignment: null,
    budget_duration_sec: 86_400,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    user_count: 0,
    total_spend: 0,
    total_reserved: 0,
    ...overrides,
  }
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(
  opts: {
    budgets?: Budget[]
    resetLogs?: BudgetResetLog[]
    users?: User[]
    /** What a create answers with, for the case that drives a refusal. */
    createBudget?: () => Response
    /** The same, for an edit. */
    updateBudget?: () => Response
    failedUserUpdates?: string[]
    updateUser?: (userId: string) => Response | Promise<Response>
  } = {},
) {
  let list = [...(opts.budgets ?? [])]
  const resetLogs = opts.resetLogs ?? []
  const users = opts.users ?? []
  const context = organizationContext()

  return vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()

      if (url.includes(`${API_ROOT}/users`)) {
        if (method === "PATCH") {
          const userId = decodeURIComponent(url.split("/").pop() ?? "")
          if (opts.failedUserUpdates?.includes(userId)) {
            return jsonResponse({ detail: "User update failed" }, 500)
          }
          if (opts.updateUser) {
            return opts.updateUser(userId)
          }
          return jsonResponse(testUser(userId))
        }
        return jsonResponse(users)
      }

      if (url.includes(`${API_ROOT}/budgets`)) {
        if (url.includes("/reset-logs")) {
          return jsonResponse(resetLogs)
        }
        if (method === "POST") {
          if (opts.createBudget) return opts.createBudget()
          const body = JSON.parse(String(init?.body)) as Partial<Budget>
          const row = budget({
            budget_id: "new-budget-id-0000-0000-000000000000",
            name: body.name ?? null,
            max_budget: body.max_budget ?? null,
            budget_duration_sec: body.budget_duration_sec ?? null,
          })
          list = [...list, row]
          return jsonResponse(row)
        }
        if (method === "PATCH") {
          if (opts.updateBudget) return opts.updateBudget()
          const id = decodeURIComponent(url.split("/").pop() ?? "")
          const body = JSON.parse(String(init?.body)) as Partial<Budget>
          list = list.map((b) => (b.budget_id === id ? { ...b, ...body } : b))
          return jsonResponse(list.find((b) => b.budget_id === id))
        }
        if (method === "DELETE") {
          const id = decodeURIComponent(url.split("/").pop() ?? "")
          list = list.filter((b) => b.budget_id !== id)
          return new Response(null, { status: 204 })
        }
        return jsonResponse(list)
      }
      if (url.includes(`${API_ROOT}/organizations/me/budgets`)) {
        return jsonResponse({ data: [], count: 0 })
      }
      if (url.includes(`${API_ROOT}/organizations/me/spend-ceilings`)) {
        return jsonResponse({ data: [], count: 0 })
      }
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(context)
      return jsonResponse([])
    })
}

function renderPage(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  // The assignment picker asks the organization roster what to call each person,
  // and that read is gated on the `organizations` surface, so the page needs the
  // deployment context the shell always gives it.
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    </DeploymentProvider>,
  )
}

describe("DeploymentBudgetsPage", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("keeps the page's create action visible while the dialog is open", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await screen.findByText("No budgets yet")
    const trigger = screen.getByRole("button", { name: "Create budget" })
    await user.click(trigger)
    await screen.findByRole("dialog")
    expect(trigger).toBeInTheDocument()
  })

  it("names the object in the title and the budget in the description when editing", async () => {
    mockApi({ budgets: [budget({ name: "team-free-tier" })] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("team-free-tier")).closest("tr")!
    await pressRowAction(user, "Edit…", row)
    // A dialog title is a noun phrase, so the budget it names is in the
    // description rather than folded into the title.
    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveAccessibleName("Edit budget")
    // The accessible description, not the text: `toHaveTextContent` passes on a
    // paragraph a screen reader never reaches, and what this case is about is
    // that the budget is announced with the dialog. `FormDialog` wires the
    // description through `aria-describedby`.
    expect(dialog).toHaveAccessibleDescription(
      expect.stringContaining("team-free-tier") as unknown as string,
    )
  })

  it("shows onboarding when there are no budgets", async () => {
    mockApi({ budgets: [] })
    renderPage(<DeploymentBudgetsPage />)

    expect(await screen.findByText("No budgets yet")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Create your first budget" }),
    ).toBeInTheDocument()
    // The heading keeps its action beside the empty state's, which offers the
    // same thing in the operator's own words. A dialog is over the page, and
    // the heading's action is where focus returns when one closes.
    expect(
      screen.getByRole("button", { name: "Create budget" }),
    ).toBeInTheDocument()
    // Only the onboarding panel shows: the table (and its own "no rows" fallback,
    // whose "cap spending" text is unique to it) is suppressed so the two empty
    // states are not stacked.
    expect(screen.queryByText(/cap spending/)).not.toBeInTheDocument()
    expect(
      screen.queryByRole("grid", { name: "Budgets" }),
    ).not.toBeInTheDocument()
  })

  it("copies the full budget id, of which the table shows only a prefix", async () => {
    mockApi({
      budgets: [budget({ budget_id: "11111111-2222-3333-4444-555555555555" })],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await user.click(
      within(row).getByRole("button", { name: "Copy budget id" }),
    )

    expect(await navigator.clipboard.readText()).toBe(
      "11111111-2222-3333-4444-555555555555",
    )
  })

  it("lists a budget with its limit and humanized reset period", async () => {
    mockApi({
      budgets: [budget({ max_budget: 100, budget_duration_sec: 604_800 })],
    })
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    expect(within(row).getByText("$100.00")).toBeInTheDocument()
    expect(within(row).getByText("Weekly")).toBeInTheDocument()
  })

  it("counts a one hour period in the singular", async () => {
    mockApi({ budgets: [budget({ budget_duration_sec: 3600 })] })
    renderPage(<DeploymentBudgetsPage />)

    expect(await screen.findByText("Every 1 hour")).toBeInTheDocument()
  })

  it("renders an unlimited budget without a spend bar", async () => {
    mockApi({
      budgets: [
        budget({ max_budget: null, budget_duration_sec: null, user_count: 0 }),
      ],
    })
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    // One vocabulary across both budget pages, where this table used to say
    // "Unlimited" and the organization one "No limit" for the same state.
    expect(within(row).getByText("No limit")).toBeInTheDocument()
    expect(within(row).getByText("No reset")).toBeInTheDocument()
    expect(within(row).getByText("No users assigned")).toBeInTheDocument()
  })

  it("names a token cap instead of calling the budget unlimited", async () => {
    // A budget capping only tokens refuses requests, so the page it is
    // inspected from must not read as though nothing binds it.
    mockApi({
      budgets: [
        budget({
          max_budget: null,
          token_limit: 1_000_000,
          budget_duration_sec: null,
          user_count: 0,
        }),
      ],
    })
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    expect(within(row).getByText("1,000,000 tokens")).toBeInTheDocument()
    expect(within(row).queryByText("No limit")).not.toBeInTheDocument()
  })

  it("shows an aggregate spend bar across assigned users", async () => {
    mockApi({
      budgets: [budget({ max_budget: 100, user_count: 3, total_spend: 150 })],
    })
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    // 3 users × $100 = $300 allocated; $150 spent.
    expect(within(row).getByText("$150.00")).toBeInTheDocument()
    expect(within(row).getByText("of $300.00")).toBeInTheDocument()
    const bar = within(row).getByRole("progressbar")
    expect(bar).toHaveAttribute("aria-valuenow", "50")
  })

  it("says what an unnamed budget will be called, before it is saved", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await screen.findByText("No budgets yet")
    await user.click(
      screen.getByRole("button", { name: "Create your first budget" }),
    )
    expect(
      screen.getByText(/Left blank, it is shown as "No limit"/),
    ).toBeInTheDocument()

    await user.type(screen.getByLabelText("Spending limit (USD)"), "250")
    await user.click(screen.getByRole("radio", { name: "Weekly" }))
    expect(
      screen.getByText(/Left blank, it is shown as "\$250.00 \/ 7 days"/),
    ).toBeInTheDocument()
  })

  it("creates a budget, posting the limit and chosen period", async () => {
    const fetchMock = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await screen.findByText("No budgets yet")
    await user.click(
      screen.getByRole("button", { name: "Create your first budget" }),
    )
    await user.type(screen.getByLabelText("Name (optional)"), "team-free-tier")
    await user.type(screen.getByLabelText("Spending limit (USD)"), "250")
    await user.click(screen.getByRole("radio", { name: "Weekly" }))
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    const post = fetchMock.mock.calls.find(
      ([u, init]) =>
        String(u).includes(`${API_ROOT}/budgets`) &&
        (init?.method ?? "") === "POST",
    )
    expect(JSON.parse(String(post?.[1]?.body))).toEqual({
      name: "team-free-tier",
      max_budget: 250,
      token_limit: null,
      request_limit: null,
      budget_duration_sec: 604_800,
    })

    // The created budget shows its name in the table.
    expect(await screen.findByText("team-free-tier")).toBeInTheDocument()
  })

  it("assigns the new budget to chosen users on create", async () => {
    const fetchMock = mockApi({
      budgets: [],
      users: [testUser("alice"), testUser("bob")],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await screen.findByText("No budgets yet")
    await user.click(
      screen.getByRole("button", { name: "Create your first budget" }),
    )
    await user.type(screen.getByLabelText("Spending limit (USD)"), "100")
    // Pick a user from the assignment combobox, then submit.
    await user.type(
      screen.getByLabelText("Assign to people (optional)"),
      "alice",
    )
    await user.click(await screen.findByRole("option", { name: /alice/ }))
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    // The chosen user is PATCHed onto the newly created budget's id.
    const patch = await vi.waitFor(() => {
      const call = fetchMock.mock.calls.find(
        ([u, init]) =>
          String(u).includes(`${API_ROOT}/users/alice`) &&
          (init?.method ?? "") === "PATCH",
      )
      if (!call) throw new Error("no PATCH yet")
      return call
    })
    expect(JSON.parse(String(patch[1]?.body))).toEqual({
      budget_id: "new-budget-id-0000-0000-000000000000",
    })
  })

  it("seeds a fresh draft from either opener, header or empty state", async () => {
    // Keying the create dialog on an open counter is only correct while every
    // opener bumps it, and this page has two: the heading's Create budget and
    // the empty state's Create your first budget. A missed one opens on the
    // last draft, which here is a duplicate budget one press away.
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(screen.getByLabelText("Name (optional)"), "team-a")
    // A typed draft is dirty, so leaving goes through the guard.
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    await user.click(screen.getByRole("button", { name: "Create budget" }))
    expect(screen.getByLabelText("Name (optional)")).toHaveValue("")

    // And back the other way, so neither opener is the only one asserted.
    await user.type(screen.getByLabelText("Name (optional)"), "team-b")
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    await user.click(
      screen.getByRole("button", { name: "Create your first budget" }),
    )
    expect(screen.getByLabelText("Name (optional)")).toHaveValue("")
  })

  it("retries the assignments the form now shows, not the set that failed", async () => {
    // The fields stay editable while Retry is offered, so the retry is the
    // operator's chance to fix the selection. Replaying the original ids would
    // drop whoever they added in the meantime and close as though it worked.
    let failFirst = true
    const fetchMock = mockApi({
      budgets: [],
      users: [testUser("alice"), testUser("bob")],
      updateUser: (userId) => {
        if (userId === "alice" && failFirst) {
          failFirst = false
          return jsonResponse({ detail: "User update failed" }, 500)
        }
        return jsonResponse(testUser(userId))
      },
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create budget" }),
    )
    await user.type(
      screen.getByLabelText("Assign to people (optional)"),
      "alice",
    )
    await user.click(await screen.findByRole("option", { name: /alice/ }))
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Create budget",
      }),
    )
    expect(
      await screen.findByText(/these people were not updated: alice/),
    ).toBeInTheDocument()

    // Add the second person, then retry.
    await user.clear(screen.getByLabelText("Assign to people (optional)"))
    await user.type(screen.getByLabelText("Assign to people (optional)"), "bob")
    await user.click(await screen.findByRole("option", { name: /bob/ }))
    // A field edited meanwhile is saved onto the budget the first try created.
    await user.click(
      screen.getByRole("button", { name: "Token and request limits" }),
    )
    await user.type(screen.getByLabelText("Request limit"), "1")
    await user.click(screen.getByRole("button", { name: "Retry assignments" }))

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    const patched = fetchMock.mock.calls
      .filter(([, init]) => (init?.method ?? "") === "PATCH")
      .map(([url]) => String(url))
    expect(patched.some((url) => url.includes("bob"))).toBe(true)
    const budgetPatch = fetchMock.mock.calls.find(
      ([url, init]) =>
        (init?.method ?? "") === "PATCH" &&
        String(url).includes(`${API_ROOT}/budgets/`),
    )
    expect(JSON.parse(String(budgetPatch?.[1]?.body))).toMatchObject({
      request_limit: 1,
    })
    // And still one budget, which is what the retry exists to protect.
    expect(
      fetchMock.mock.calls.filter(([, init]) => (init?.method ?? "") === "POST")
        .length,
    ).toBe(1)
  })

  it("does not carry one row's refused edit into the next row's dialog", async () => {
    // The create dialog's twin. The update mutation lives below the edit
    // dialog's key, so a 409 taken on budget A cannot still be on screen when
    // budget B's Edit is pressed.
    mockApi({
      budgets: [
        budget({ budget_id: "a", name: "alpha" }),
        budget({ budget_id: "b", name: "beta" }),
      ],
      updateBudget: () =>
        jsonResponse({ detail: "A budget named beta already exists" }, 409),
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const rowA = await screen.findByRole("row", { name: /alpha/ })
    await pressRowAction(user, "Edit…", rowA)
    await user.clear(screen.getByLabelText("Name (optional)"))
    await user.type(screen.getByLabelText("Name (optional)"), "beta")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: "Save" }),
    )
    expect(
      await screen.findByText(/A budget named beta already exists/),
    ).toBeVisible()

    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    const rowB = screen.getByRole("row", { name: /beta/ })
    await pressRowAction(user, "Edit…", rowB)
    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(screen.queryByText(/A budget named beta already exists/)).toBeNull()
  })

  it("returns focus to the heading trigger when the empty state has gone", async () => {
    // The first budget created retires the panel the CTA sits in, so
    // react-aria has nothing to restore focus to and it falls to body, which
    // restarts Tab at the top of the document. `returnFocusRef` names the
    // heading's own trigger, which outlives the create.
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(screen.getByLabelText("Name (optional)"), "team-a")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Create budget",
      }),
    )

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Create budget" }),
      ).toHaveFocus(),
    )
  })

  it("keeps the onboarding panel mounted while its dialog is open", async () => {
    // react-aria returns focus to whatever opened the dialog. An empty-state
    // CTA that unmounts on open leaves it nothing to return to, so focus lands
    // on body and Tab restarts at the top of the document.
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const cta = await screen.findByRole("button", {
      name: "Create your first budget",
    })
    await user.click(cta)
    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(cta).toBeVisible()

    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    await waitFor(() => expect(cta).toHaveFocus())
  })

  it("does not greet the next open with the last one's refusal", async () => {
    // The create mutation lives below the dialog's key, so it is remounted with
    // the form: a 409 from one attempt cannot still be on screen when the
    // dialog is opened again. Left above the key, the banner survives, and the
    // second open reads as though this attempt had already failed.
    mockApi({
      budgets: [],
      createBudget: () =>
        jsonResponse({ detail: "A budget named team-a already exists" }, 409),
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create budget" }),
    )
    await user.type(screen.getByLabelText("Name (optional)"), "team-a")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Create budget",
      }),
    )
    expect(
      await screen.findByText(/A budget named team-a already exists/),
    ).toBeVisible()

    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    await user.click(screen.getByRole("button", { name: "Create budget" }))
    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(
      screen.queryByText(/A budget named team-a already exists/),
    ).toBeNull()
  })

  it("keeps failed initial assignments retryable without creating another budget", async () => {
    const fetchMock = mockApi({
      budgets: [],
      users: [testUser("alice")],
      failedUserUpdates: ["alice"],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(
      screen.getByLabelText("Assign to people (optional)"),
      "alice",
    )
    await user.click(await screen.findByRole("option", { name: /alice/ }))
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    expect(
      await screen.findByText(/these people were not updated: alice/),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry assignments" }))
    await vi.waitFor(() => {
      const patches = fetchMock.mock.calls.filter(
        ([url, init]) =>
          String(url).includes(`${API_ROOT}/users/alice`) &&
          (init?.method ?? "") === "PATCH",
      )
      expect(patches).toHaveLength(2)
    })

    const budgetPosts = fetchMock.mock.calls.filter(
      ([url, init]) =>
        String(url).includes(`${API_ROOT}/budgets`) &&
        (init?.method ?? "") === "POST",
    )
    expect(budgetPosts).toHaveLength(1)
  })

  it("closes the form when a retried assignment finally succeeds", async () => {
    // The retry's answer is what decides whether the form is done, so it has to
    // be awaited. Left open, `pendingAssignments` clears the moment the
    // assignments land, the label reverts to "Create budget", and the next
    // press creates a second budget for the same people.
    let patches = 0
    const fetchMock = mockApi({
      budgets: [],
      users: [testUser("alice")],
      updateUser: () => {
        patches += 1
        return patches === 1
          ? jsonResponse({ detail: "User update failed" }, 500)
          : jsonResponse(testUser("alice"))
      },
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(
      screen.getByLabelText("Assign to people (optional)"),
      "alice",
    )
    await user.click(await screen.findByRole("option", { name: /alice/ }))
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    expect(
      await screen.findByText(/these people were not updated: alice/),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry assignments" }))

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    const budgetPosts = fetchMock.mock.calls.filter(
      ([url, init]) =>
        String(url).includes(`${API_ROOT}/budgets`) &&
        (init?.method ?? "") === "POST",
    )
    expect(budgetPosts).toHaveLength(1)
  })

  it("prevents closing the form while initial user assignments are pending", async () => {
    let resolveUserUpdate: ((response: Response) => void) | undefined
    const userUpdate = new Promise<Response>((resolve) => {
      resolveUserUpdate = resolve
    })
    mockApi({
      budgets: [],
      users: [testUser("alice")],
      updateUser: () => userUpdate,
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(
      screen.getByLabelText("Assign to people (optional)"),
      "alice",
    )
    await user.click(await screen.findByRole("option", { name: /alice/ }))
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    await vi.waitFor(() =>
      expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled(),
    )
    await act(async () => {
      resolveUserUpdate?.(jsonResponse(testUser("alice")))
      await userUpdate
    })
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Cancel" }),
      ).not.toBeInTheDocument(),
    )
  })

  it("does not submit a non-finite budget limit", async () => {
    const fetchMock = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.type(screen.getByLabelText("Spending limit (USD)"), "1e309")

    expect(screen.getByRole("button", { name: "Create budget" })).toBeDisabled()
    expect(
      fetchMock.mock.calls.some(
        ([url, init]) =>
          String(url).includes(`${API_ROOT}/budgets`) &&
          (init?.method ?? "") === "POST",
      ),
    ).toBe(false)
  })

  it("blocks a custom period below one whole day instead of rounding it to zero", async () => {
    const fetchMock = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.click(screen.getByRole("radio", { name: "Custom" }))
    await user.click(screen.getByLabelText("Every N days"))
    await user.paste("0.1")

    expect(
      await screen.findByText("Enter a whole number of days."),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Create budget" })).toBeDisabled()
    expect(
      fetchMock.mock.calls.some(
        ([u, init]) =>
          String(u).includes(`${API_ROOT}/budgets`) &&
          (init?.method ?? "") === "POST",
      ),
    ).toBe(false)
  })

  it("rejects a fractional custom period instead of rounding it up", async () => {
    const fetchMock = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Create your first budget" }),
    )
    await user.click(screen.getByRole("radio", { name: "Custom" }))
    await user.click(screen.getByLabelText("Every N days"))
    await user.paste("1.5")

    // 1.5 is flagged and blocks submit, never silently rounded to 2 days.
    expect(
      await screen.findByText("Enter a whole number of days."),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Create budget" })).toBeDisabled()
    expect(
      fetchMock.mock.calls.some(
        ([u, init]) =>
          String(u).includes(`${API_ROOT}/budgets`) &&
          (init?.method ?? "") === "POST",
      ),
    ).toBe(false)
  })

  it("keeps a fractional edit visible with an error and blocks save (does not wipe the field)", async () => {
    // 14 days is a custom period (not a preset), so Edit opens with the field
    // seeded to "14"; making it fractional exercises the committed-value path the
    // paste-into-empty tests miss.
    mockApi({ budgets: [budget({ budget_duration_sec: 1_209_600 })] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "Edit…", row)
    const field = await screen.findByLabelText("Every N days")
    expect(field).toHaveValue("14")

    await user.type(field, ".5")

    // The invalid entry persists with an error instead of being wiped, and Save is
    // blocked so it cannot clear the committed period to "no reset".
    expect(field).toHaveValue("14.5")
    expect(
      screen.getByText("Enter a whole number of days."),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled()
  })

  it("creates an unlimited budget when the limit is left blank", async () => {
    const fetchMock = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    await screen.findByText("No budgets yet")
    await user.click(
      screen.getByRole("button", { name: "Create your first budget" }),
    )
    // Leave the limit blank; keep "No reset" (the default selection).
    await user.click(screen.getByRole("button", { name: "Create budget" }))

    const post = fetchMock.mock.calls.find(
      ([u, init]) =>
        String(u).includes(`${API_ROOT}/budgets`) &&
        (init?.method ?? "") === "POST",
    )
    expect(JSON.parse(String(post?.[1]?.body))).toEqual({
      name: null,
      max_budget: null,
      token_limit: null,
      request_limit: null,
      budget_duration_sec: null,
    })
  })

  it("opens the edit form seeded from the row's Edit action", async () => {
    mockApi({
      budgets: [budget({ max_budget: 42, budget_duration_sec: 86_400 })],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "Edit…", row)

    expect(
      await screen.findByRole("button", { name: "Save" }),
    ).toBeInTheDocument()
    expect(screen.getByLabelText("Spending limit (USD)")).toHaveValue("42")
  })

  it("leaves the people alone when the roster lands after the form opened", async () => {
    const held = budget()
    const fetchMock = mockApi({
      budgets: [held],
      users: [{ ...testUser("alice"), budget_id: held.budget_id }],
    })
    const answer = fetchMock.getMockImplementation()!
    let isRosterUp = false
    fetchMock.mockImplementation(async (input, init) =>
      !isRosterUp && String(input).includes(`${API_ROOT}/users`)
        ? jsonResponse({ detail: "Roster unavailable" }, 503)
        : answer(input, init),
    )
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await screen.findByText(/Roster unavailable/)
    await pressRowAction(user, "Edit…", row)
    const name = await screen.findByLabelText("Name (optional)")
    expect(screen.getByText(/had not loaded when this opened/)).toBeVisible()

    // The page reads the roster again when the network comes back.
    isRosterUp = true
    act(() => {
      onlineManager.setOnline(false)
      onlineManager.setOnline(true)
    })
    await waitFor(() =>
      expect(screen.queryByText(/Roster unavailable/)).toBeNull(),
    )

    await user.clear(name)
    await user.type(name, "Renamed")
    await user.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    const patches = fetchMock.mock.calls
      .filter(([, init]) => init?.method === "PATCH")
      .map(([url]) => String(url))
    expect(patches).toEqual([`${API_ROOT}/budgets/${held.budget_id}`])
  })

  it("puts back a person an earlier, part-failed save took off the budget", async () => {
    const held = budget()
    const fetchMock = mockApi({
      budgets: [held],
      users: [
        { ...testUser("alice"), budget_id: held.budget_id },
        testUser("carol"),
      ],
      failedUserUpdates: ["carol"],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)
    const toggle = async (name: string) => {
      const box = screen.getByLabelText("Assign to people (optional)")
      await user.clear(box)
      await user.type(box, name)
      await user.click(
        await screen.findByRole("option", { name: new RegExp(name) }),
      )
    }
    const userWrites = () =>
      fetchMock.mock.calls
        .filter(
          ([url, init]) =>
            init?.method === "PATCH" &&
            String(url).includes(`${API_ROOT}/users/`),
        )
        .map(([url, init]) => [
          String(url).split("/").pop(),
          JSON.parse(String(init?.body)).budget_id,
        ])

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "Edit…", row)
    await screen.findByLabelText("Assign to people (optional)")
    await toggle("alice")
    await toggle("carol")
    await user.click(screen.getByRole("button", { name: "Save" }))
    await screen.findByText(/these people were not updated: carol/)
    expect(userWrites()).toEqual([
      ["carol", held.budget_id],
      ["alice", null],
    ])

    await toggle("carol")
    await toggle("alice")
    await user.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(userWrites().slice(2)).toEqual([["alice", held.budget_id]])
  })

  it("edits the token and request caps a budget holds", async () => {
    const fetchMock = mockApi({
      budgets: [budget({ token_limit: 5000, request_limit: 10 })],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "Edit…", row)
    expect(await screen.findByLabelText("Token limit")).toBeVisible()
    expect(screen.getByLabelText("Token limit")).toHaveValue("5000")

    await user.clear(screen.getByLabelText("Request limit"))
    await user.type(screen.getByLabelText("Request limit"), "1")
    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([, init]) => init?.method === "PATCH"),
      ).toBe(true),
    )
    const patch = fetchMock.mock.calls.find(
      ([, init]) => init?.method === "PATCH",
    )
    expect(JSON.parse(String(patch?.[1]?.body))).toMatchObject({
      token_limit: 5000,
      request_limit: 1,
    })
  })

  it("marks a budget an organization owns and withholds assignment on it", async () => {
    // /api/v1/users refuses to cap a gateway user at a tenant's budget, so offering
    // the multiselect would be offering a save that answers 404.
    mockApi({
      budgets: [
        budget({ organization_id: "99999999-8888-7777-6666-555555555555" }),
      ],
      users: [testUser("alice")],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    expect(within(row).getByText("Organization")).toBeInTheDocument()

    await pressRowAction(user, "Edit…", row)
    expect(
      await screen.findByRole("button", { name: "Save" }),
    ).toBeInTheDocument()
    expect(screen.queryByText("Assign to people (optional)")).toBeNull()
    expect(screen.getByText(/belongs to an organization/)).toBeInTheDocument()
  })

  it("keeps the assignment control on the deployment's own budget", async () => {
    mockApi({ budgets: [budget()], users: [testUser("alice")] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    expect(within(row).queryByText("Organization")).toBeNull()

    await pressRowAction(user, "Edit…", row)
    expect(
      await screen.findByText("Assign to people (optional)"),
    ).toBeInTheDocument()
  })

  it("reveals per-user reset history on demand", async () => {
    mockApi({
      budgets: [budget()],
      resetLogs: [
        {
          id: 1,
          user_id: "alice",
          budget_id: "11111111-2222-3333-4444-555555555555",
          previous_spend: 12.5,
          reset_at: "2026-02-01T00:00:00+00:00",
          next_reset_at: "2026-02-02T00:00:00+00:00",
        },
      ],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "History", row)

    expect(await screen.findByText("alice")).toBeInTheDocument()
    expect(screen.getByText("$12.50")).toBeInTheDocument()
  })

  it("keeps a horizontal swipe past the reset history's edge inside it", async () => {
    mockApi({
      budgets: [budget()],
      resetLogs: [
        {
          id: 1,
          user_id: "alice",
          budget_id: "11111111-2222-3333-4444-555555555555",
          previous_spend: 12.5,
          reset_at: "2026-02-01T00:00:00+00:00",
          next_reset_at: "2026-02-02T00:00:00+00:00",
        },
      ],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "History", row)

    const history = await screen.findByText("Spend cleared")
    // jsdom lays nothing out, so the container's own classes are the only
    // reachable expression of "this table scrolls sideways and stops at its edge"
    // rather than chaining a swipe into browser history.
    expect(history.closest("table")?.parentElement).toHaveClass(
      "overscroll-x-contain",
    )
  })

  it("names the person in the reset history instead of their billing id", async () => {
    const uuid = "81e24d08-7d1e-4287-a074-54aa57d9debc"
    mockApi({
      budgets: [budget()],
      users: [{ ...testUser(uuid), alias: "Alice Example" }],
      resetLogs: [
        {
          id: 1,
          user_id: uuid,
          budget_id: "11111111-2222-3333-4444-555555555555",
          previous_spend: 12.5,
          reset_at: "2026-02-01T00:00:00+00:00",
          next_reset_at: "2026-02-02T00:00:00+00:00",
        },
      ],
    })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "History", row)

    const named = await screen.findByText("Alice Example")
    expect(named).toHaveAttribute("title", uuid)
    expect(screen.queryByText(uuid)).not.toBeInTheDocument()
  })

  it("deletes a budget after an explicit confirm", async () => {
    const fetchMock = mockApi({ budgets: [budget()] })
    const user = userEvent.setup()
    renderPage(<DeploymentBudgetsPage />)

    const row = (await screen.findByText("11111111")).closest("tr")!
    await pressRowAction(user, "Delete…", row)
    const dialog = await screen.findByRole("alertdialog")
    expect(within(dialog).getByText(/lose this limit/)).toBeInTheDocument()
    await user.click(
      within(dialog).getByRole("button", { name: "Delete permanently" }),
    )

    const del = fetchMock.mock.calls.find(
      ([u, init]) =>
        String(u).includes(`${API_ROOT}/budgets/`) &&
        (init?.method ?? "") === "DELETE",
    )
    expect(del).toBeDefined()
    expect(screen.queryByText("11111111")).not.toBeInTheDocument()
  })

  it("withholds Delete on a budget an organization owns", async () => {
    const user = userEvent.setup()
    // /api/v1/budgets refuses to delete a tenant's budget.
    mockApi({
      budgets: [
        budget({ budget_id: "b1", name: "Team monthly" }),
        budget({
          budget_id: "b2",
          name: "Tenant cap",
          organization_id: "99999999-8888-7777-6666-555555555555",
        }),
      ],
    })
    renderPage(<DeploymentBudgetsPage />)

    const tenantRow = (await screen.findByText("Tenant cap")).closest("tr")!
    expect(await findRowMenuItem(user, "Delete…", tenantRow)).toBeNull()

    const ownRow = screen.getByText("Team monthly").closest("tr")!
    expect(await getRowMenuItem(user, "Delete…", ownRow)).toBeInTheDocument()
    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it("names itself for the deployment, not the organization", async () => {
    mockApi({ budgets: [budget({ name: "Deployment wide" })] })
    renderPage(<DeploymentBudgetsPage />)

    expect(await screen.findByText("Deployment wide")).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { name: "Deployment budgets" }),
    ).toBeInTheDocument()
  })
})
