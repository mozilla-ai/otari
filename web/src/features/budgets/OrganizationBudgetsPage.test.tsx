import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useLocation } from "@tanstack/react-router"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  OrganizationBudget,
  OrganizationContext,
  OrganizationSpendCeiling,
} from "@/client"
import {
  OrganizationBudgetsPage,
  SpendAndBudgetsPage,
} from "@/features/budgets/OrganizationBudgetsPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organization,
  organizationContext,
  organizationSpendCeiling as spendCeiling,
  workspace,
} from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

interface RecordedRequest {
  url: string
  method: string
  body: unknown
}

function organizationBudget(
  overrides: Partial<OrganizationBudget> = {},
): OrganizationBudget {
  return {
    budget_id: "bbbbbbbb-1111-2222-3333-444444444444",
    organization_id: "11111111-1111-1111-1111-111111111111",
    name: "Engineering monthly",
    max_budget: 250,
    token_limit: null,
    request_limit: null,
    budget_duration_sec: null,
    reset_alignment: "calendar_month",
    ceiling_count: 0,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  }
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

// Mocked at the `@/client` boundary (a real `fetch`), per the standards: the
// hooks and their invalidation are part of what is under test.
function catalogModel(id: string) {
  return {
    id,
    object: "model",
    created: 0,
    owned_by: id.split(":")[0],
    pricing_source: "none",
  }
}

function mockApi({
  budgets = [organizationBudget()],
  ceilings = [] as OrganizationSpendCeiling[],
  writeStatus = 201,
  budgetsGate,
  models = [] as string[],
  deleteStatus = 200,
  ceilingDeleteStatus = 200,
}: {
  budgets?: OrganizationBudget[]
  ceilings?: OrganizationSpendCeiling[]
  writeStatus?: number
  /** What GET /v1/models serves, which is where the provider picker looks. */
  models?: string[]
  /** What a budget delete answers: 409 is the one a held budget gets. */
  deleteStatus?: number
  /** What a ceiling delete answers; 404 is a ceiling already gone. */
  ceilingDeleteStatus?: number
  // Holds the budget list in flight, so a dialog can be opened before it
  // lands: that is when a default arriving after mount is observable.
  budgetsGate?: Promise<unknown>
} = {}) {
  const requests: RecordedRequest[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    requests.push({
      url,
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })
    if (url.includes(`${API_ROOT}/organizations/me/spend-ceilings`)) {
      if (method === "GET") {
        // Honors the window, like the endpoint: a test that ignored it could
        // not tell a paged read from a read of everything.
        const params = new URL(url, "http://localhost").searchParams
        const skip = Number(params.get("skip") ?? 0)
        const limit = Number(params.get("limit") ?? 100)
        return jsonResponse({
          data: ceilings.slice(skip, skip + limit),
          count: ceilings.length,
        })
      }
      if (method === "DELETE")
        return ceilingDeleteStatus === 200
          ? jsonResponse({ message: "deleted" })
          : jsonResponse({ detail: "No ceiling here" }, ceilingDeleteStatus)
      return jsonResponse(spendCeiling(), writeStatus)
    }
    if (url.includes(`${API_ROOT}/organizations/me/budgets`)) {
      if (method === "GET") {
        if (budgetsGate) await budgetsGate
        return jsonResponse({ data: budgets, count: budgets.length })
      }
      if (method === "DELETE")
        return deleteStatus === 200
          ? jsonResponse({ message: "deleted" })
          : jsonResponse(
              { detail: "This budget still holds 2 ceilings" },
              deleteStatus,
            )
      return jsonResponse(organizationBudget(), writeStatus)
    }
    if (url.endsWith(`${API_ROOT}/models`)) {
      return jsonResponse({ object: "list", data: models.map(catalogModel) })
    }
    if (url.includes(`${API_ROOT}/workspaces`)) {
      return jsonResponse({
        data: [workspace({ name: "Engineering" })],
        count: 1,
      })
    }
    return jsonResponse([])
  })
  return requests
}

// The caller this page exists for: an admin who does not operate the
// deployment. The fixture defaults to an owner who does, which is the one
// caller that would reach the other page instead.
const admin = (overrides: Partial<OrganizationContext> = {}) =>
  organizationContext({
    role: "admin",
    deployment_operator: false,
    ...overrides,
  })

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const tree = (context: OrganizationContext) => (
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>
        <OrganizationBudgetsPage organization={context} />
      </QueryClientProvider>
    </DeploymentProvider>
  )
  const result = render(tree(admin()))
  // Switching organization invalidates every query rather than remounting this
  // page, so the page seeing a new context in place is what a switch looks like
  // from here.
  return {
    ...result,
    switchTo: (context: OrganizationContext) => result.rerender(tree(context)),
  }
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("OrganizationBudgetsPage", () => {
  it("reads only the organization's own surfaces, never the deployment's", async () => {
    // The point of the page. /api/v1/budgets and /api/v1/scoped-budgets answer 403
    // to a tenant, so touching either would paint a refusal on a page that is
    // the admin's to use.
    const requests = mockApi()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    const read = requests.map((request) => request.url)
    expect(
      read.some((url) => url.includes(`${API_ROOT}/organizations/me/budgets`)),
    ).toBe(true)
    expect(
      read.some((url) =>
        url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
      ),
    ).toBe(true)
    for (const url of read) {
      expect(url).not.toMatch(/\/api\/v1\/budgets/)
      expect(url).not.toMatch(/\/api\/v1\/scoped-budgets/)
    }
  })

  it("lists a budget with its limit, period and how many ceilings hold it", async () => {
    mockApi({ budgets: [organizationBudget({ ceiling_count: 2 })] })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })
    // Awaited: `DataTable` renders the grid with a loading row, so the grid
    // exists a beat before its rows do.
    expect(
      await within(table).findByText("Engineering monthly"),
    ).toBeInTheDocument()
    expect(within(table).getByText(/250/)).toBeInTheDocument()
    expect(within(table).getByText(/1st at 00:00 UTC/)).toBeInTheDocument()
    expect(within(table).getByText("2 ceilings")).toBeInTheDocument()
  })

  it("shows each budget's short id and copies the full one, for the end-user API", async () => {
    mockApi({
      budgets: [
        organizationBudget(),
        organizationBudget({
          budget_id: "cccccccc-1111-2222-3333-555555555555",
          name: "Support weekly",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })
    expect(
      await within(table).findByRole("columnheader", { name: "ID" }),
    ).toBeInTheDocument()
    const first = (await within(table).findByText("bbbbbbbb")).closest("tr")!
    const second = within(table).getByText("cccccccc").closest("tr")!
    expect(within(first).getByText("Engineering monthly")).toBeInTheDocument()
    expect(within(second).getByText("Support weekly")).toBeInTheDocument()

    await user.click(
      within(second).getByRole("button", { name: "Copy budget id" }),
    )
    expect(await navigator.clipboard.readText()).toBe(
      "cccccccc-1111-2222-3333-555555555555",
    )
  })

  it("shows no spend column on a budget, because that figure is not the tenant's", async () => {
    // The deployment page sums `users.spend`, which is deployment-wide and has
    // no tenancy column, so the same column here would be a cross-tenant read.
    mockApi()
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })
    expect(
      within(table).queryByRole("columnheader", { name: /spent/i }),
    ).toBeNull()
  })

  it("creates a budget as a calendar period rather than a duration", async () => {
    // A duration is measured from the last reset, so "Monthly" as 30 days is a
    // 1.5 percent more generous product than the calendar month an admin means.
    const requests = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    await user.click(screen.getByRole("button", { name: "Add budget" }))
    await user.type(screen.getByLabelText("Name"), "Design")
    await user.type(screen.getByLabelText("Limit (USD)"), "75")
    const submit = screen.getAllByRole("button", { name: "Add budget" }).at(-1)
    await user.click(submit as HTMLElement)

    await waitFor(() =>
      expect(
        requests.some(
          (request) =>
            request.method === "POST" &&
            request.url.includes(`${API_ROOT}/organizations/me/budgets`),
        ),
      ).toBe(true),
    )
    const posted = requests.find(
      (request) =>
        request.method === "POST" &&
        request.url.includes(`${API_ROOT}/organizations/me/budgets`),
    )
    expect(posted?.body).toMatchObject({
      name: "Design",
      max_budget: 75,
      reset_alignment: "calendar_month",
      budget_duration_sec: null,
    })
  })

  it("says what an unnamed budget will be called, before it is saved", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    await user.click(screen.getByRole("button", { name: "Add budget" }))
    await user.type(screen.getByLabelText("Limit (USD)"), "75")
    expect(
      screen.getByText(/Left blank, that is "\$75.00 \/ month"/),
    ).toBeInTheDocument()
  })

  it("refuses a limit that is not an amount rather than sending it", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    await user.click(screen.getByRole("button", { name: "Add budget" }))
    await user.type(screen.getByLabelText("Limit (USD)"), "-5")

    const submit = screen.getAllByRole("button", { name: "Add budget" }).at(-1)
    expect(submit).toBeDisabled()
  })

  it("creates a budget capping requests alone", async () => {
    const requests = mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    await user.click(screen.getByRole("button", { name: "Add budget" }))
    await user.click(
      screen.getByRole("button", { name: "Token and request limits" }),
    )
    await user.type(screen.getByLabelText("Request limit"), "1")
    const submit = screen.getAllByRole("button", { name: "Add budget" }).at(-1)
    await user.click(submit as HTMLElement)

    await waitFor(() =>
      expect(requests.some((request) => request.method === "POST")).toBe(true),
    )
    const posted = requests.find((request) => request.method === "POST")
    expect(posted?.body).toMatchObject({
      max_budget: null,
      token_limit: null,
      request_limit: 1,
    })
  })

  it("opens an edit on the counts the budget already caps", async () => {
    // Collapsed, a cap in force would be one click from view and easy to
    // forget while changing the dollar figure beside it.
    const requests = mockApi({
      budgets: [organizationBudget({ token_limit: 5000, request_limit: 10 })],
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })

    await user.click(await within(table).findByRole("button", { name: "Edit" }))
    expect(screen.getByLabelText("Token limit")).toBeVisible()
    expect(screen.getByLabelText("Token limit")).toHaveValue("5000")
    expect(screen.getByLabelText("Request limit")).toHaveValue("10")

    await user.clear(screen.getByLabelText("Token limit"))
    await user.click(screen.getByRole("button", { name: "Save budget" }))
    await waitFor(() =>
      expect(requests.some((request) => request.method === "PATCH")).toBe(true),
    )
    const patched = requests.find((request) => request.method === "PATCH")
    expect(patched?.body).toMatchObject({
      token_limit: null,
      request_limit: 10,
    })
  })

  it("refuses a request limit that is not a whole number", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization budgets" })

    await user.click(screen.getByRole("button", { name: "Add budget" }))
    await user.click(
      screen.getByRole("button", { name: "Token and request limits" }),
    )
    // Rounds to a whole 1 once converted, so it must be refused as typed.
    await user.type(
      screen.getByLabelText("Request limit"),
      "1.0000000000000001",
    )

    const submit = screen.getAllByRole("button", { name: "Add budget" }).at(-1)
    expect(submit).toBeDisabled()
  })

  it("says a blank limit means no limit rather than zero", async () => {
    mockApi({ budgets: [organizationBudget({ max_budget: null })] })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })
    expect(await within(table).findByText("No limit")).toBeInTheDocument()
  })

  it("does not greet the next budget delete with the last one's refusal", async () => {
    const requests = mockApi({
      budgets: [
        organizationBudget({ budget_id: "b-one", name: "one" }),
        organizationBudget({
          budget_id: "b-two",
          name: "two",
          ceiling_count: 2,
        }),
      ],
      deleteStatus: 409,
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })

    const deletes = await within(table).findAllByRole("button", {
      name: "Delete",
    })
    await user.click(deletes[0])
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Delete budget",
      }),
    )
    expect(await screen.findByText(/still holds/)).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())

    await user.click(deletes[1])
    const next = await screen.findByRole("alertdialog")
    expect(within(next).queryByText(/still holds/)).toBeNull()
    expect(requests.filter((one) => one.method === "DELETE")).toHaveLength(1)
  })

  it("does not greet the next budget open with the last attempt's refusal", async () => {
    // The create and update mutations live inside the dialog, below the card's
    // key, so the remount that clears the draft clears the refusal too. Held in
    // the card they outlived it, and a failed edit of one row was what the next
    // row's dialog showed.
    mockApi({ writeStatus: 409 })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Add budget" }))
    await user.type(await screen.findByLabelText(/^Name/), "team-a")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Add budget",
      }),
    )
    expect(await screen.findByRole("alert")).toBeInTheDocument()

    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    await user.click(screen.getByRole("button", { name: "Add budget" }))

    const reopened = await screen.findByRole("dialog")
    expect(within(reopened).queryByRole("alert")).toBeNull()
    expect(within(reopened).getByLabelText(/^Name/)).toHaveValue("")
  })

  it("does not greet the next ceiling open with the last attempt's refusal", async () => {
    mockApi({ writeStatus: 409 })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Add ceiling" }))
    const dialog = await screen.findByRole("dialog", {
      name: "New spend ceiling",
    })
    await user.type(within(dialog).getByLabelText(/^Name/), "whole org")
    await user.click(
      within(dialog).getByRole("button", { name: "Add ceiling" }),
    )
    expect(await screen.findByRole("alert")).toBeInTheDocument()

    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "New spend ceiling" }),
      ).toBeNull(),
    )
    await user.click(screen.getByRole("button", { name: "Add ceiling" }))

    const reopened = await screen.findByRole("dialog", {
      name: "New spend ceiling",
    })
    expect(within(reopened).queryByRole("alert")).toBeNull()
  })

  it("narrows a ceiling to a provider picked from the ones served here", async () => {
    // The instance is free text on the wire (a provider configured in
    // config.yml has no row to point at), so a typo used to store a cap that
    // narrowed to nothing and then quietly never bit. The list is read off the
    // catalog because /v1/providers is operator-only and this page is the one
    // an admin who is not an operator lands on.
    const requests = mockApi({ models: ["openai-eu:gpt-4o"] })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Add ceiling" }))
    const dialog = await screen.findByRole("dialog", {
      name: "New spend ceiling",
    })
    await user.click(
      within(dialog).getByRole("button", { name: /show suggestions/i }),
    )
    await user.click(await screen.findByRole("option", { name: "openai-eu" }))
    await user.click(
      within(dialog).getByRole("button", { name: "Add ceiling" }),
    )

    await waitFor(() => {
      const write = requests.find(
        (request) =>
          request.method === "POST" &&
          request.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
      )
      expect(write?.body).toMatchObject({ provider_key_id: "openai-eu" })
    })
  })

  it("warns that deleting a held budget will be refused, before trying", async () => {
    mockApi({ budgets: [organizationBudget({ ceiling_count: 3 })] })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization budgets",
    })

    await user.click(
      await within(table).findByRole("button", { name: "Delete" }),
    )

    expect(
      await screen.findByText(
        /held by 3 spend ceilings, so this will be refused/,
      ),
    ).toBeInTheDocument()
  })

  it("does not greet the next ceiling delete with the last one's refusal", async () => {
    mockApi({
      ceilings: [
        spendCeiling({ id: "c-one", name: "one" }),
        spendCeiling({ id: "c-two", name: "two" }),
      ],
      ceilingDeleteStatus: 404,
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })

    const deletes = await within(table).findAllByRole("button", {
      name: "Delete",
    })
    await user.click(deletes[0])
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Delete ceiling",
      }),
    )
    expect(await screen.findByText(/No ceiling here/)).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())

    await user.click(deletes[1])
    const next = await screen.findByRole("alertdialog")
    expect(within(next).queryByText(/No ceiling here/)).toBeNull()
  })

  it("says what a ceiling capped at tokens has used of them", async () => {
    // A token or request cap refuses requests whatever the dollars say, so the
    // cell that says what is spent has to say this too.
    mockApi({
      ceilings: [
        spendCeiling({
          max_budget: null,
          current_spend: 0,
          token_limit: 1_000_000,
          current_tokens: 1_000_000,
          request_limit: 10,
          current_requests: 4,
          reserved_requests: 1,
          period_end: null,
        }),
      ],
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(
      await within(table).findByText(
        "1,000,000 of 1,000,000 tokens, 4 (+1 held) of 10 requests",
      ),
    ).toBeInTheDocument()
  })

  it("reads a token count as zero once its period has ended", async () => {
    mockApi({
      ceilings: [
        spendCeiling({
          max_budget: null,
          token_limit: 1_000_000,
          current_tokens: 900_000,
          period_end: "2026-01-01T00:00:00+00:00",
        }),
      ],
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(
      await within(table).findByText("0 of 1,000,000 tokens"),
    ).toBeInTheDocument()
  })

  it("shows the dollars spent under a ceiling that caps nothing", async () => {
    mockApi({
      ceilings: [
        spendCeiling({
          max_budget: null,
          current_spend: 12.5,
          period_end: null,
        }),
      ],
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(await within(table).findByText(/^\$12\.50/)).toBeInTheDocument()
  })

  it("lists a ceiling with what it caps and what it has spent", async () => {
    mockApi({
      ceilings: [
        spendCeiling({
          scope_type: "workspace",
          scope_id: workspace().id,
          current_spend: 12.5,
          reserved_spend: 2,
        }),
      ],
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(
      await within(table).findByText("Engineering (workspace)"),
    ).toBeInTheDocument()
    expect(within(table).getByText("Every provider")).toBeInTheDocument()
    // Reserved counts towards the cap and is not spend yet, so both are shown:
    // the ceiling refuses on their sum.
    expect(within(table).getByText(/held/)).toBeInTheDocument()
  })

  it("shows nothing spent once a ceiling's period has ended", async () => {
    mockApi({
      ceilings: [
        spendCeiling({ current_spend: 95, period_end: "2026-01-01T00:00:00Z" }),
      ],
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(await within(table).findByText("$0.00")).toBeInTheDocument()
    expect(within(table).queryByText("$95.00")).not.toBeInTheDocument()
  })

  it("asks for a page of ceilings rather than walking them", async () => {
    const requests = mockApi({
      ceilings: Array.from({ length: 30 }, (_, index) =>
        spendCeiling({
          id: `cccccccc-1111-2222-3333-${String(index).padStart(12, "0")}`,
        }),
      ),
    })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    // A header row and a page of 25, not all 30.
    await waitFor(() => {
      expect(within(table).getAllByRole("row")).toHaveLength(26)
    })
    expect(
      requests.some((request) =>
        request.url.includes("/spend-ceilings?skip=0&limit=25"),
      ),
    ).toBe(true)
  })

  it("pages the ceilings without reading the rest", async () => {
    const user = userEvent.setup()
    const requests = mockApi({
      ceilings: Array.from({ length: 30 }, (_, index) =>
        spendCeiling({
          id: `cccccccc-1111-2222-3333-${String(index).padStart(12, "0")}`,
        }),
      ),
    })
    renderPage()

    await screen.findByRole("grid", { name: "Organization spend ceilings" })
    await user.click(
      screen.getByRole("button", { name: "Next page, spend ceilings" }),
    )

    await waitFor(() => {
      expect(
        requests.some((request) =>
          request.url.includes("/spend-ceilings?skip=25&limit=25"),
        ),
      ).toBe(true)
    })
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    // The tail: five rows and the header.
    await waitFor(() => {
      expect(within(table).getAllByRole("row")).toHaveLength(6)
    })
  })

  it("goes back to the first page when the organization changes", async () => {
    // Switching invalidates every query rather than remounting the page, so the
    // window survives the switch. Left alone, the new organization is asked for
    // a page its shorter list does not reach, that answers empty, the card steps
    // back, and the two walk down a page per request until they meet zero.
    const user = userEvent.setup()
    const requests = mockApi({
      ceilings: Array.from({ length: 30 }, (_, index) =>
        spendCeiling({
          id: `cccccccc-1111-2222-3333-${String(index).padStart(12, "0")}`,
        }),
      ),
    })
    const { switchTo } = renderPage()

    await screen.findByRole("grid", { name: "Organization spend ceilings" })
    await user.click(
      screen.getByRole("button", { name: "Next page, spend ceilings" }),
    )
    await waitFor(() => {
      expect(
        requests.some((request) => request.url.includes("skip=25&limit=25")),
      ).toBe(true)
    })

    const box = screen.getByRole("textbox", {
      name: "Page number, spend ceilings",
    })
    expect(box).toHaveValue("2")

    switchTo(
      admin({
        organization: {
          ...admin().organization,
          id: "99999999-1111-2222-3333-444444444444",
        },
      }),
    )

    // Back to the first window, so the new organization is never asked for a
    // page its list may not reach.
    await waitFor(() => {
      expect(
        screen.getByRole("textbox", { name: "Page number, spend ceilings" }),
      ).toHaveValue("1")
    })
  })

  it("marks a ceiling whose budget is set outside the organization", async () => {
    // What the otari-ai cutover writes. Listed rather than hidden, because it is
    // enforcing today and omitting it would let the page read as uncapped.
    mockApi({ ceilings: [spendCeiling({ manageable: false })] })
    renderPage()

    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    expect(
      await within(table).findByText("Set at the deployment level"),
    ).toBeInTheDocument()
  })

  it("never names the deployment operator to a tenant", async () => {
    // An operator is an internal role a tenant can neither see nor change, so
    // no copy on this page may explain a limit by naming one.
    mockApi({ ceilings: [spendCeiling({ manageable: false })] })
    const { container } = renderPage()
    // Awaited past the loading rows, so the assertion reads the real copy rather
    // than a table that has not rendered its marker yet.
    await screen.findByText("Set at the deployment level")

    expect(container.textContent).not.toMatch(/operator/i)
    expect(container.textContent).not.toMatch(/superuser/i)
  })

  it("creates a ceiling against the whole organization by default", async () => {
    const requests = mockApi()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization spend ceilings" })

    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    const submit = screen.getAllByRole("button", { name: "Add ceiling" }).at(-1)
    await user.click(submit as HTMLElement)

    await waitFor(() =>
      expect(
        requests.some(
          (request) =>
            request.method === "POST" &&
            request.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
        ),
      ).toBe(true),
    )
    const posted = requests.find(
      (request) =>
        request.method === "POST" &&
        request.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
    )
    expect(posted?.body).toMatchObject({
      scope_type: "organization",
      scope_id: organization().id,
      budget_id: organizationBudget().budget_id,
    })
  })

  it("creates a ceiling against the workspace that was picked", async () => {
    // The other half of the target control. Both options carry a real id, so
    // the one guard against them being swapped is that each posts its own.
    const requests = mockApi()
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization spend ceilings" })

    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    await user.click(screen.getByRole("button", { name: /Capping/ }))
    await user.click(
      await screen.findByRole("option", { name: "Engineering (workspace)" }),
    )
    await user.click(
      screen
        .getAllByRole("button", { name: "Add ceiling" })
        .at(-1) as HTMLElement,
    )

    await waitFor(() => {
      const posted = requests.find(
        (request) =>
          request.method === "POST" &&
          request.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
      )
      expect(posted?.body).toMatchObject({
        scope_type: "workspace",
        scope_id: workspace().id,
      })
    })
  })

  it("seeds the new organization after a switch, not the one it opened on", async () => {
    // The dialog seeds its target on mount and this page is not remounted by a
    // switch, so without the organization in its key the next open would post
    // the previous organization's id, which is not among the options it offers
    // and submits as a workspace.
    const requests = mockApi()
    const user = userEvent.setup()
    const { switchTo } = renderPage()
    await screen.findByRole("grid", { name: "Organization spend ceilings" })
    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    await screen.findByRole("dialog", { name: "New spend ceiling" })

    const moved = organization({
      id: "77777777-7777-7777-7777-777777777777",
      name: "Second Organization",
    })
    switchTo(admin({ organization: moved }))

    // The frame opened on the previous organization is gone, so this is a fresh
    // open against the new one.
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "New spend ceiling" }),
      ).toBeNull(),
    )
    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    await screen.findByRole("dialog", { name: "New spend ceiling" })
    await user.click(
      screen
        .getAllByRole("button", { name: "Add ceiling" })
        .at(-1) as HTMLElement,
    )

    await waitFor(() => {
      const posted = requests.find(
        (request) =>
          request.method === "POST" &&
          request.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
      )
      expect(posted?.body).toMatchObject({
        scope_type: "organization",
        scope_id: moved.id,
      })
    })
  })

  it("drops an open edit when the organization changes under it", async () => {
    // `editing` and `pendingDelete` hold rows, not ids, and a switch leaves this
    // page mounted. Without the reset the frame stays open naming a ceiling from
    // the organization the reader has just left, and saving PATCHes an id the
    // new organization does not own.
    const requests = mockApi({ ceilings: [spendCeiling()] })
    const user = userEvent.setup()
    const { switchTo } = renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    await user.click(await within(table).findByRole("button", { name: "Edit" }))
    await screen.findByRole("dialog", { name: "Edit spend ceiling" })

    switchTo(
      admin({
        organization: organization({
          id: "77777777-7777-7777-7777-777777777777",
          name: "Second Organization",
        }),
      }),
    )

    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "Edit spend ceiling" }),
      ).toBeNull(),
    )
    expect(requests.some((request) => request.method === "PATCH")).toBe(false)
  })

  it("offers an unnamed budget by what it caps, without saying the figure twice", async () => {
    mockApi({
      budgets: [
        organizationBudget({
          budget_id: "04f2f38a-1111-1111-1111-111111111111",
          name: null,
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization spend ceilings" })

    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    await user.click(screen.getByRole("button", { name: /Budget/ }))

    expect(
      await screen.findByRole("option", { name: "$250.00 / month" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("option", { name: /04f2f38a/ })).toBeNull()
  })

  it("will not offer a ceiling with no budget to hold", async () => {
    mockApi({ budgets: [] })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("grid", { name: "Organization spend ceilings" })

    await user.click(screen.getByRole("button", { name: "Add ceiling" }))

    expect(await screen.findByText(/Add a budget first/)).toBeInTheDocument()
  })

  it("will not save a ceiling still holding a budget the organization does not own", async () => {
    // `Select` carries an unmatched value as its own option rather than
    // dropping it, so the deployment budget stays selected and Save looked
    // enabled while submitting an id the endpoint answers 404 for.
    mockApi({
      ceilings: [
        spendCeiling({
          manageable: false,
          // A budget id that is not among the organization's own, which is what
          // `manageable: false` means on the wire.
          budget_id: "dddddddd-9999-9999-9999-999999999999",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })

    await user.click(await within(table).findByRole("button", { name: "Edit" }))

    expect(
      await screen.findByText(/Choose one of your own to take it over/),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save ceiling" })).toBeDisabled()
  })

  it("says a deployment-set ceiling has no budget of this organization's to move to", async () => {
    mockApi({
      budgets: [],
      ceilings: [
        spendCeiling({
          manageable: false,
          budget_id: "dddddddd-9999-9999-9999-999999999999",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })

    await user.click(await within(table).findByRole("button", { name: "Edit" }))

    // There is none to choose, so "choose one of your own" would send the
    // operator looking for a choice the form does not offer.
    expect(await screen.findByText(/Add a budget first/)).toBeInTheDocument()
    expect(
      screen.queryByText(/Choose one of your own to take it over/),
    ).toBeNull()
  })

  it("announces the budget refusal on the Budget control, not five fields below it", async () => {
    // Two of the three reasons this form blocks are about this one choice, so
    // they are announced with it. The third, "add a budget first", is about the
    // list rather than the choice and stays prose.
    mockApi({
      ceilings: [
        spendCeiling({
          manageable: false,
          budget_id: "dddddddd-9999-9999-9999-999999999999",
        }),
      ],
    })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })
    await user.click(await within(table).findByRole("button", { name: "Edit" }))

    const refusal = await screen.findByText(
      /Choose one of your own to take it over/,
    )
    // Inside the Budget control's own group rather than at the foot of the
    // dialog. Asserted as containment, not as `aria-describedby`: measured,
    // `forms/Select` renders its message as a plain span and puts nothing on
    // the trigger, so the association a `Field` would give does not exist here
    // (reported separately).
    const group = refusal.closest('[data-slot="select"]')
    expect(group).not.toBeNull()
    expect(group?.textContent).toContain("Budget")
  })

  it("keeps a ceiling clean when the budget list lands after the dialog opens", async () => {
    // The default budget is part of the seed and arrives with the list, which
    // this holds until the dialog is already open. Seeded at mount alone the
    // choice would stay blank; compared against a seed recomputed per render it
    // would read dirty the moment the list answered, and Escape would ask to
    // discard a form nobody typed in.
    let release = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    mockApi({
      budgets: [organizationBudget({ name: "Team" })],
      budgetsGate: gate,
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Add ceiling" }))
    const dialog = await screen.findByRole("dialog", {
      name: "New spend ceiling",
    })
    release()

    // The default arrives and is taken, rather than leaving the choice blank.
    await waitFor(() =>
      expect(
        within(dialog).getByRole("button", { name: /Budget/ }),
      ).toHaveTextContent(/Team/),
    )

    // And it is part of the seed: nothing was typed, so Escape closes.
    await user.keyboard("{Escape}")
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "New spend ceiling" }),
      ).toBeNull(),
    )
  })

  it("sends only the label and the budget when editing a ceiling", async () => {
    // The endpoint ignores the scope on a PATCH, because changing it would move
    // the ceiling to another identity while carrying its spend.
    const requests = mockApi({ ceilings: [spendCeiling()] })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })

    await user.click(await within(table).findByRole("button", { name: "Edit" }))
    await user.type(screen.getByLabelText("Name"), "Whole org")
    await user.click(screen.getByRole("button", { name: "Save ceiling" }))

    await waitFor(() =>
      expect(requests.some((request) => request.method === "PATCH")).toBe(true),
    )
    const patched = requests.find((request) => request.method === "PATCH")
    expect(Object.keys(patched?.body as object).sort()).toEqual([
      "budget_id",
      "name",
    ])
  })

  it("seeds each opener's dialog fresh, whichever one was used last", async () => {
    // Keying a dialog on an open counter is only right if every opener bumps
    // it. Both cards have two, Add and a row's Edit, and one that skipped the
    // bump would leave the previous open's values in the fields.
    const requests = mockApi({ ceilings: [spendCeiling({ name: "Prod cap" })] })
    const user = userEvent.setup()
    renderPage()
    const table = await screen.findByRole("grid", {
      name: "Organization spend ceilings",
    })

    // Edit first, so the add that follows has something to inherit.
    await user.click(await within(table).findByRole("button", { name: "Edit" }))
    expect(screen.getByLabelText("Name")).toHaveValue("Prod cap")
    await user.click(screen.getByRole("button", { name: "Cancel" }))

    await user.click(screen.getByRole("button", { name: "Add ceiling" }))
    expect(screen.getByLabelText("Name")).toHaveValue("")

    // And the other way round: a typed add must not reach the next edit.
    await user.type(screen.getByLabelText("Name"), "Abandoned")
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    await user.click(within(table).getByRole("button", { name: "Edit" }))
    expect(screen.getByLabelText("Name")).toHaveValue("Prod cap")
    expect(requests.some((request) => request.method === "PATCH")).toBe(false)
  })

  it("names a failed workspace roster instead of just offering no workspaces", async () => {
    // Without this the owner sees the consequence (no workspace to pick, rows
    // reading "A workspace") and never the cause.
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/workspaces`)) {
        return jsonResponse({ detail: "workspaces unavailable" }, 500)
      }
      if (url.includes(`${API_ROOT}/organizations/me/spend-ceilings`)) {
        return jsonResponse({ data: [], count: 0 })
      }
      if (url.includes(`${API_ROOT}/organizations/me/budgets`)) {
        return jsonResponse({ data: [organizationBudget()], count: 1 })
      }
      return jsonResponse([])
    })
    renderPage()

    expect((await screen.findAllByRole("alert")).length).toBeGreaterThan(0)
  })

  it("reports a failed read rather than an empty organization", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      jsonResponse({ detail: "nope" }, 500),
    )
    renderPage()

    // An empty table after a failed read says "nothing is capped", which is the
    // opposite of what a 500 means.
    expect((await screen.findAllByRole("alert")).length).toBeGreaterThan(0)
  })
})

describe("SpendAndBudgetsPage", () => {
  function renderRoute(contextResponse: () => Response) {
    const requests = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input)
        if (url.endsWith(`${API_ROOT}/organizations/me`)) {
          return contextResponse()
        }
        if (url.includes(`${API_ROOT}/organizations/me/`)) {
          return jsonResponse({ data: [], count: 0 })
        }
        return jsonResponse([])
      })
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    render(
      <DeploymentProvider value={bootstrap()}>
        <QueryClientProvider client={client}>
          <SpendAndBudgetsPage />
        </QueryClientProvider>
      </DeploymentProvider>,
      {
        wrapper: withRouter({
          url: "/budgets",
          routes: [{ path: "/", element: <LocationProbe /> }],
        }),
      },
    )
    return requests
  }

  it("gives an operator who manages the organization its budgets, not the deployment's", async () => {
    const requests = renderRoute(() =>
      jsonResponse(organizationContext({ deployment_operator: true })),
    )

    expect(
      await screen.findByRole("heading", { name: "Spend & budgets" }),
    ).toBeInTheDocument()
    expect(
      await screen.findByRole("grid", { name: "Organization budgets" }),
    ).toBeInTheDocument()
    // Withheld at the request, not only in the markup: no deployment-wide read.
    const read = requests.mock.calls.map(([url]) => String(url))
    expect(read.some((url) => /\/api\/v1\/budgets/.test(url))).toBe(false)
    expect(read.some((url) => /\/api\/v1\/scoped-budgets/.test(url))).toBe(
      false,
    )
    expect(read.some((url) => /\/api\/v1\/users/.test(url))).toBe(false)
  })

  it("sends a caller with no organization to the index", async () => {
    const requests = renderRoute(() =>
      jsonResponse({ detail: "Organization not found" }, 404),
    )

    expect(await screen.findByTestId("loc")).toHaveTextContent(/^\/$/)
    expect(
      requests.mock.calls.some(([input]) => String(input).includes("/budgets")),
    ).toBe(false)
  })
})

/** Reports where a navigation landed. */
function LocationProbe() {
  return <div data-testid="loc">{useLocation().pathname}</div>
}
