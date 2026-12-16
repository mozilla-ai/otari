import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type {
  Budget,
  DeploymentBootstrap,
  OrganizationContext,
  OrganizationMember,
  ScopedBudget,
  User,
  Workspace,
  WorkspaceBudgetDefault,
  WorkspaceMember,
} from "@/client"
import { OrganizationMembersPage } from "@/features/organization/OrganizationMembersPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ToastProvider } from "@/shared/hooks/useToast"
import {
  bootstrap,
  budget,
  organizationContext,
  organizationMember,
  scopedBudget,
  user,
  workspace,
  workspaceBudgetDefault,
  workspaceMember,
} from "@/tests/fixtures"
import {
  findRowMenuItem,
  getRowMenuItem,
  pressRowAction,
} from "@/tests/rowMenu"
import { pickOption, selectTrigger } from "@/tests/select"
import { ENDED_REASONS } from "./roles"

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

function mockApi(opts: {
  context?: OrganizationContext
  members?: OrganizationMember[]
  workspaces?: Workspace[]
  // Holds the workspace roster in flight, so the dialog can be typed into
  // before its default lands: `fetchAllPaged` walks every page, so on a cold
  // cache that is the real order.
  workspacesGate?: Promise<unknown>
  inviteResult?: unknown
  bulkInviteResult?: unknown
  // The gateway's spend rows. The roster joins them on `attribution_user_id`
  // to show what a member may call and what they have spent, neither of which
  // is a column on the membership itself.
  users?: User[]
  // Workspace rosters, keyed by workspace id, and the ceilings keyed on those
  // membership rows. Together they answer "which workspaces, and what budget in
  // each", which the editor writes to.
  workspaceMembers?: Record<string, WorkspaceMember[]>
  scopedBudgets?: ScopedBudget[]
  // What each workspace hands a new member, keyed by workspace id. A join
  // materializes a ceiling under each, as the server's budget listener does.
  workspaceDefaults?: Record<string, WorkspaceBudgetDefault[]>
  // Held until resolved, so a test can open the editor before the defaults land.
  defaultsGate?: Promise<void>
  // A returning member's ceiling, keyed by workspace id: a join gives it back
  // in place of the default, as the server keeps the membership's ceilings.
  keptCeilings?: Record<string, string>
  // Workspaces whose default fails to read.
  defaultsFailFor?: string[]
  // The editor picks a budget rather than typing an amount, so the list has to
  // be served for the picker to have anything in it.
  budgets?: Budget[]
  // What GET /models serves the caller, which is where the model-access picker
  // looks: the organization's own providers and the deployment's managed models.
  models?: string[]
  // What a tenant's picker offers instead: the organization's own budgets. Its
  // ceilings are `scopedBudgets`, read through the organization's surface.
  organizationBudgets?: Budget[]
  // The other view of the member list: the memberships that grant nothing. The
  // two views are exclusive, as the route's are, so a row belongs to one list.
  endedMembers?: OrganizationMember[]
}) {
  const context = opts.context ?? organizationContext()
  const members = opts.members ?? [organizationMember()]
  const workspaces = opts.workspaces ?? []
  const users = opts.users ?? []
  const workspaceMembers = opts.workspaceMembers ?? {}
  const scopedBudgets = opts.scopedBudgets ?? []
  const workspaceDefaults = opts.workspaceDefaults ?? {}
  const budgetList = opts.budgets ?? []
  const catalogModels = (opts.models ?? []).map((id) => ({
    id,
    object: "model",
    owned_by: id.split(":")[0],
  }))
  const organizationBudgets = opts.organizationBudgets ?? []
  const endedMembers = opts.endedMembers ?? []
  const requests: Request[] = []

  const ceilingFor = (membershipId: string) =>
    scopedBudgets.find(
      (budget) =>
        budget.scope_type === "workspace_member" &&
        budget.scope_id === membershipId &&
        // The aggregate one, as the route matches it: a ceiling carrying a
        // provider key caps that credential rather than the membership.
        budget.provider_key_id === null,
    ) ?? null
  const joined = (member: OrganizationMember): OrganizationMember => ({
    ...member,
    workspaces: workspaces.flatMap((workspace) =>
      (workspaceMembers[workspace.id] ?? [])
        .filter((row) => row.user_id === member.user_id)
        .map((row) => {
          const ceiling = ceilingFor(row.id)
          return {
            workspace_id: workspace.id,
            workspace_name: workspace.name,
            workspace_member_id: row.id,
            role: row.role,
            ceiling: ceiling
              ? {
                  id: ceiling.id,
                  budget_id: ceiling.budget_id,
                  max_budget: ceiling.max_budget,
                }
              : null,
          }
        }),
    ),
    // Withheld from a caller who does not operate the deployment, which is what
    // the route does with these deployment-wide figures.
    attribution: context.deployment_operator
      ? (() => {
          const row = users.find(
            (user) => user.user_id === member.attribution_user_id,
          )
          return row
            ? {
                spend: row.spend,
                reserved: row.reserved,
                blocked: row.blocked,
                allowed_models: row.allowed_models,
                allowed_tools: row.allowed_tools,
              }
            : null
        })()
      : null,
  })

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    requests.push({
      url,
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })

    if (url.endsWith(`${API_ROOT}/models`)) {
      return jsonResponse({ object: "list", data: catalogModels })
    }
    if (url.includes(`${API_ROOT}/aliases`)) {
      return jsonResponse([])
    }
    if (url.includes(`${API_ROOT}/budgets`)) {
      return jsonResponse(budgetList)
    }
    if (url.includes(`${API_ROOT}/scoped-budgets`)) {
      if (method === "GET") return jsonResponse(scopedBudgets)
      return jsonResponse(
        scopedBudgets[0] ?? {},
        method === "DELETE" ? 204 : 200,
      )
    }
    if (url.includes("/member-budget-policies")) {
      if (opts.defaultsGate) await opts.defaultsGate
      const id = url.split(`${API_ROOT}/workspaces/`)[1]?.split("/")[0] ?? ""
      if (opts.defaultsFailFor?.includes(id)) {
        return jsonResponse({ detail: "unavailable" }, 500)
      }
      const rows = workspaceDefaults[id] ?? []
      return jsonResponse({ data: rows, count: rows.length })
    }
    if (url.includes("/members") && url.includes(`${API_ROOT}/workspaces/`)) {
      const id = url.split(`${API_ROOT}/workspaces/`)[1]?.split("/")[0] ?? ""
      const roster = workspaceMembers[id] ?? []
      if (method === "GET") {
        return jsonResponse({ data: roster, count: roster.length })
      }
      if (method === "POST" && opts.workspaceDefaults) {
        const userId = url.split("/members/")[1]?.split("?")[0] ?? ""
        const joinedRow = workspaceMember({
          id: `joined-${id}`,
          workspace_id: id,
          user_id: userId,
          role: "member",
        })
        workspaceMembers[id] = [...roster, joinedRow]
        const kept = opts.keptCeilings?.[id]
        if (kept && !workspaceDefaults[id]?.length) {
          scopedBudgets.push(
            scopedBudget({
              id: `kept-${id}`,
              scope_type: "workspace_member",
              scope_id: joinedRow.id,
              provider_key_id: null,
              budget_id: kept,
            }),
          )
        }
        for (const fallback of workspaceDefaults[id] ?? []) {
          scopedBudgets.push(
            scopedBudget({
              id: kept ? `kept-${id}` : `materialized-${fallback.id}`,
              scope_type: "workspace_member",
              scope_id: joinedRow.id,
              provider_key_id: fallback.provider_key_id,
              budget_id: kept ?? fallback.budget_id,
            }),
          )
        }
        return jsonResponse(joinedRow, 201)
      }
      return jsonResponse(roster[0] ?? {})
    }
    if (url.includes(`${API_ROOT}/workspaces`)) {
      if (opts.workspacesGate) await opts.workspacesGate
      return jsonResponse({ data: workspaces, count: workspaces.length })
    }
    if (url.includes(`${API_ROOT}/users`)) {
      return jsonResponse(method === "PATCH" ? users[0] : users)
    }
    if (url.includes(`${API_ROOT}/organizations/me/member-invitations/bulk`)) {
      return jsonResponse(opts.bulkInviteResult)
    }
    if (url.includes(`${API_ROOT}/organizations/me/member-invitations`)) {
      if (method === "POST") {
        return jsonResponse(
          opts.inviteResult ?? {
            invitation_id: "invitation-1",
            organization_member_id: "invited-membership",
            email: "new@example.com",
            role: "member",
            status: "invited",
            mail_sent: false,
            accept_link: "/#/accept-invitation?token=abc123",
            expires_at: "2026-01-08T00:00:00+00:00",
            created_at: "2026-01-01T00:00:00+00:00",
          },
          201,
        )
      }
      return jsonResponse({ message: "Invitation revoked" })
    }
    if (url.includes(`${API_ROOT}/organizations/me/budgets`)) {
      return jsonResponse({
        data: organizationBudgets,
        count: organizationBudgets.length,
      })
    }
    if (url.includes(`${API_ROOT}/organizations/me/spend-ceilings`)) {
      if (method === "GET") {
        return jsonResponse({
          data: scopedBudgets,
          count: scopedBudgets.length,
        })
      }
      return jsonResponse(scopedBudgets[0] ?? {}, method === "POST" ? 201 : 200)
    }
    if (url.includes("/restore")) {
      return jsonResponse(endedMembers[0] ?? members[0])
    }
    if (url.includes(`${API_ROOT}/organizations/me/members`)) {
      if (method === "GET") {
        // The window and the view, like the route: a test that ignored either
        // could not tell a paged read from a read of everything, nor one view of
        // the list from another. The reason filters as the server filters, so a
        // test puts every ended row in one list and presses the tab it wants.
        const params = new URL(url, "http://localhost").searchParams
        const skip = Number(params.get("skip") ?? 0)
        const limit = Number(params.get("limit") ?? 100)
        const reason = params.get("ended")
        const listed = reason
          ? endedMembers.filter((one) => one.ended_reason === reason)
          : members
        return jsonResponse({
          data: listed.slice(skip, skip + limit).map(joined),
          count: listed.length,
        })
      }
      if (method === "POST") {
        return jsonResponse(
          { status: "active", email: "new@example.com", role: "member" },
          201,
        )
      }
      return jsonResponse(members[0])
    }
    return jsonResponse(context)
  })

  return requests
}

function renderPage(
  ui: ReactElement,
  bootstrapOverrides: Partial<DeploymentBootstrap> = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap(bootstrapOverrides)}>
      <QueryClientProvider client={client}>
        <ToastProvider>{ui}</ToastProvider>
      </QueryClientProvider>
    </DeploymentProvider>,
  )
}

const OWNER = organizationMember({
  organization_member_id: "owner-membership",
  user_id: "aaaaaaaa-0000-0000-0000-000000000000",
  full_name: "Operator",
  role: "owner",
})
const SECOND = "66666666-6666-6666-6666-666666666666"

// What the scope control seeds from and writes back unchanged when the operator
// does not touch it, which is what makes the access write assertable here.
const ANALYST_ACCESS = ["openai:gpt-4o"]

const ANALYST = organizationMember({
  organization_member_id: "analyst-membership",
  user_id: "bbbbbbbb-0000-0000-0000-000000000000",
  full_name: "Analyst",
  email: "analyst@example.com",
  role: "member",
})

function rowFor(name: string) {
  return screen
    .getAllByRole("row")
    .find((row) => within(row).queryByText(name) !== null) as HTMLElement
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("OrganizationMembersPage", () => {
  it("lists the roster with each member's role and status", async () => {
    mockApi({ members: [OWNER, ANALYST] })
    renderPage(<OrganizationMembersPage />)

    expect(await screen.findByText("Analyst")).toBeInTheDocument()
    expect(screen.getByText("analyst@example.com")).toBeInTheDocument()
    expect(selectTrigger("Organization role for Analyst")).toHaveTextContent(
      "Member",
    )
  })

  it("changes a member's role through the membership endpoint", async () => {
    const requests = mockApi({ members: [OWNER, ANALYST] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pickOption(user, "Organization role for Analyst", "Viewer")

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.url).toContain(
      `${API_ROOT}/organizations/me/members/analyst-membership`,
    )
    expect(patch?.body).toEqual({ role: "viewer" })
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()
  })

  it("asks before making someone an organization admin", async () => {
    const requests = mockApi({ members: [OWNER, ANALYST] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pickOption(user, "Organization role for Analyst", "Admin")

    const confirm = await screen.findByRole("alertdialog")
    expect(confirm).toHaveTextContent("Make Analyst an organization admin?")
    expect(confirm).toHaveTextContent(/members of every workspace/)
    expect(requests.some((request) => request.method === "PATCH")).toBe(false)

    await user.click(
      within(confirm).getByRole("button", { name: "Make admin" }),
    )
    await waitFor(() =>
      expect(
        requests.find((request) => request.method === "PATCH")?.body,
      ).toEqual({ role: "admin" }),
    )
  })

  it("leaves the role alone when the promotion is cancelled", async () => {
    const requests = mockApi({ members: [OWNER, ANALYST] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pickOption(user, "Organization role for Analyst", "Owner")
    const confirm = await screen.findByRole("alertdialog")
    expect(confirm).toHaveTextContent("Make Analyst an organization owner?")
    await user.click(within(confirm).getByRole("button", { name: "Cancel" }))

    await waitFor(() =>
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument(),
    )
    expect(requests.some((request) => request.method === "PATCH")).toBe(false)
    expect(selectTrigger("Organization role for Analyst")).toHaveTextContent(
      "Member",
    )
  })

  describe("taking the admin role away", () => {
    const ADMIN = organizationMember({
      ...ANALYST,
      role: "admin",
    })
    const RESEARCH = workspace({ id: SECOND, name: "Research" })
    const DESIGN = workspace({
      id: "77777777-7777-7777-7777-777777777777",
      name: "Design",
    })
    const inResearch = (role: "member" | "viewer" = "member") => ({
      [SECOND]: [
        workspaceMember({
          id: "membership-1",
          workspace_id: SECOND,
          user_id: ADMIN.user_id as string,
          role,
        }),
      ],
    })

    async function demote(
      opts: Parameters<typeof mockApi>[0],
      role: "Member" | "Viewer",
    ) {
      const requests = mockApi({
        members: [OWNER, ADMIN],
        workspaces: [RESEARCH, DESIGN],
        workspaceMembers: inResearch(),
        ...opts,
      })
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)
      await screen.findByText("Analyst")
      await pickOption(actor, "Organization role for Analyst", role)
      return { requests, actor }
    }
    const isPatched = (requests: Request[]) =>
      requests.some((request) => request.method === "PATCH")

    it("names the workspaces they lose and the keys that stay off, before saving", async () => {
      const { requests, actor } = await demote({}, "Member")
      const confirm = await screen.findByRole("alertdialog")
      expect(confirm).toHaveTextContent("Make Analyst an organization member?")
      await waitFor(() =>
        expect(confirm).toHaveTextContent(
          "They lose Design, which they reach only through this role. Any API keys they have there stop working, and giving the role back does not turn those keys on again.",
        ),
      )
      expect(confirm).not.toHaveTextContent("Research")
      expect(isPatched(requests)).toBe(false)

      await actor.click(
        within(confirm).getByRole("button", { name: "Make member" }),
      )
      await waitFor(() =>
        expect(
          requests.find((request) => request.method === "PATCH")?.body,
        ).toEqual({ role: "member" }),
      )
      // Budget defaults are the editor's read, not this confirmation's.
      expect(
        requests.some(({ url }) => url.includes("member-budget-policies")),
      ).toBe(false)
    })

    it("leaves the role alone when it is cancelled", async () => {
      const { requests, actor } = await demote({}, "Member")
      const confirm = await screen.findByRole("alertdialog")
      await actor.click(within(confirm).getByRole("button", { name: "Cancel" }))
      await waitFor(() =>
        expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument(),
      )
      expect(isPatched(requests)).toBe(false)
    })

    it("says a viewer's own keys stop where they were added too, and can come back", async () => {
      await demote({}, "Viewer")
      const confirm = await screen.findByRole("alertdialog")
      await waitFor(() =>
        expect(confirm).toHaveTextContent(
          "Any API keys they created for themselves in Research stop working, and they can turn those back on if they get a higher role again.",
        ),
      )
      expect(confirm).toHaveTextContent("They lose Design")
    })

    it("reads the workspaces and the roster again rather than trusting what it has", async () => {
      const { requests } = await demote({}, "Member")
      await waitFor(() =>
        expect(
          requests.filter(({ url }) =>
            url.includes("/organizations/me/members?"),
          ),
        ).toHaveLength(2),
      )
      expect(await screen.findByRole("alertdialog")).toHaveTextContent(
        "They lose Design",
      )
    })

    it("holds the change until it can name what they lose", async () => {
      let answer = () => {}
      const workspacesGate = new Promise<void>((resolve) => {
        answer = resolve
      })
      await demote({ workspacesGate }, "Member")
      const confirm = await screen.findByRole("alertdialog")
      expect(confirm).toHaveTextContent("Checking which workspaces they lose…")
      expect(
        within(confirm).getByRole("button", { name: "Make member" }),
      ).toBeDisabled()
      answer()
      await waitFor(() =>
        expect(
          within(confirm).getByRole("button", { name: "Make member" }),
        ).toBeEnabled(),
      )
    })
  })

  it("does not offer an admin Owner in a member's role picker", async () => {
    mockApi({
      context: organizationContext({ role: "admin" }),
      members: [OWNER, ANALYST],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await user.click(selectTrigger("Organization role for Analyst"))
    const listbox = await screen.findByRole("listbox")
    expect(
      within(listbox)
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual(["Admin", "Member", "Viewer"])
  })

  it("locks the last active owner's membership rather than letting it be cleared", async () => {
    mockApi({ members: [OWNER, ANALYST] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Operator")
    const owner = rowFor("Operator")
    // Demoting or removing the last active owner leaves nobody able to manage
    // the organization, so the server refuses it and the page says so up front.
    // The reason is in each control's own name, not only in a tooltip: neither
    // takes focus while disabled, so a pointer is the only thing a `title`
    // would reach.
    expect(
      within(owner).getByLabelText(
        /Organization role for Operator \(This is the last active owner/,
      ),
    ).toBeDisabled()
    expect(await getRowMenuItem(user, /^Remove…/, owner)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      within(owner).getByRole("button", {
        name: /^Actions for .*This is the last active owner/,
      }),
    ).toBeInTheDocument()
    expect(within(owner).getByText("ACTIVE")).toBeInTheDocument()
  })

  it("suspends a member rather than deleting them, and says so", async () => {
    const requests = mockApi({ members: [OWNER, ANALYST] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(user, /^Remove…/, rowFor("Analyst"))
    expect(
      screen.getByText(/suspended rather than\s+deleted/),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Remove member" }))

    const remove = requests.find((request) => request.method === "DELETE")
    expect(remove?.url).toContain(
      `${API_ROOT}/organizations/me/members/analyst-membership`,
    )
  })

  it("shows a status rather than offering one to set", async () => {
    mockApi({ members: [OWNER, ANALYST] })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    // The gateway takes two settable statuses, and suspending is what Remove
    // already does with a confirmation in front of it, so a dropdown here would
    // be an unconfirmed removal. The other direction has no subject: a
    // suspended membership is not listable, so no row exists to reactivate.
    expect(screen.queryByLabelText("Status for Analyst")).toBeNull()
    expect(within(rowFor("Analyst")).getByText("ACTIVE")).toBeInTheDocument()
  })

  it("invites a member by address, into the workspaces that were ticked", async () => {
    const requests = mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    await pickOption(user, "Organization role", "Admin")
    // Ticked by default, since a member in no workspace can reach nothing.
    expect(await screen.findByLabelText("Production")).toBeChecked()
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    const post = requests.find((request) => request.method === "POST")
    expect(post?.url).toContain(
      `${API_ROOT}/organizations/me/member-invitations`,
    )
    expect(post?.body).toEqual({
      email: "ada@example.com",
      role: "admin",
      workspace_assignments: [{ workspace_id: "ws-1", role: "member" }],
    })
  })

  it("tells who invites an admin to no workspace that they will be in every one", async () => {
    mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.click(await screen.findByLabelText("Production"))
    const dialog = screen.getByRole("dialog")
    expect(dialog).toHaveTextContent(/no workspace, and will see nothing/)

    await pickOption(user, "Organization role", "Admin")
    expect(dialog).toHaveTextContent(/will be a member of every workspace/)
    expect(dialog).not.toHaveTextContent(/will see nothing/)

    await user.click(screen.getByLabelText("Production"))
    expect(dialog).toHaveTextContent(/will be a member of every workspace/)
  })

  it("never offers an admin Owner, which only an owner may grant", async () => {
    mockApi({
      context: organizationContext({ role: "admin" }),
      members: [OWNER],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: /Organization role/,
      }),
    )
    const listbox = await screen.findByRole("listbox")
    expect(
      within(listbox)
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual(["Member", "Viewer", "Admin"])
  })

  it("invites a viewer as a viewer of the workspaces that were ticked", async () => {
    const requests = mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    await pickOption(user, "Organization role", "Viewer")
    expect(await screen.findByLabelText("Production")).toBeChecked()
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    const post = requests.find((request) => request.method === "POST")
    expect(post?.body).toEqual({
      email: "ada@example.com",
      role: "viewer",
      workspace_assignments: [{ workspace_id: "ws-1", role: "viewer" }],
    })
  })

  it.each(["none", "delivers"] as const)(
    "offers the invitation whether or not mail is delivered (mail: %s)",
    async (mail) => {
      // Adding someone straight to `active` left an identity nobody could claim
      // where mail cannot be sent; an invitation always hands back a link.
      mockApi({ members: [OWNER] })
      renderPage(<OrganizationMembersPage />, { mail })

      await screen.findByRole("button", { name: "Invite member" })
      expect(screen.queryByRole("button", { name: "Add member" })).toBeNull()
    },
  )

  it("keeps the header trigger on screen while its dialog is open", async () => {
    // The dialog sits over the page rather than replacing the action, so the
    // control does not vanish from under the pointer while it is open.
    mockApi({ members: [OWNER] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    const add = await screen.findByRole("button", { name: "Invite member" })
    await user.click(add)

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(add).toBeVisible()
  })

  it("opens the dialog on a blank draft, not on the last one typed", async () => {
    // Reset on the way in: clearing on the way out would blank the fields
    // while the dialog is still animating away.
    mockApi({ members: [OWNER] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    // A draft this far along is dirty, so the way out is through the guard.
    await user.keyboard("{Escape}")
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

    await user.click(screen.getByRole("button", { name: "Invite member" }))
    expect(await screen.findByLabelText("Email addresses")).toHaveValue("")
  })

  it("reads nothing on its own account for the closed dialog", async () => {
    // The form is mounted from the first paint, so anything it reads would be
    // read on page load. Today it reads only the workspace list the page itself
    // needs, which is why one GET serves both.
    const requests = mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByRole("button", { name: "Invite member" })
    await waitFor(() =>
      expect(
        requests.filter((request) =>
          request.url.startsWith(`${API_ROOT}/workspaces?`),
        ),
      ).toHaveLength(1),
    )
  })

  it("leaves the default alone once the operator has cleared it", async () => {
    mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    const production = await screen.findByLabelText("Production")
    await user.click(production)

    // The seed is a starting point, not a value re-imposed on every render:
    // typing after clearing it must not tick the box again.
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    expect(production).not.toBeChecked()
  })

  it("sends no assignment list, and says so, when every workspace is unticked", async () => {
    const requests = mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    // Deliberate now rather than the default: clearing the seeded workspace is
    // a choice, and the form says what it costs before the request goes.
    await user.click(await screen.findByLabelText("Production"))
    expect(screen.getByText(/no workspace/)).toBeInTheDocument()
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    const post = requests.find((request) => request.method === "POST")
    // No assignment is not the same request as an empty list of them.
    expect(post?.body).toEqual({
      email: "ada@example.com",
      role: "member",
      workspace_assignments: null,
    })
  })

  it("offers no membership control to a caller who cannot manage the organization", async () => {
    mockApi({
      context: organizationContext({ role: "viewer" }),
      members: [OWNER, ANALYST],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    const analyst = rowFor("Analyst")
    expect(
      within(analyst).getByLabelText(
        /Organization role for Analyst \(Only organization owners and admins/,
      ),
    ).toBeDisabled()
    expect(await getRowMenuItem(user, /^Remove…/, analyst)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      within(analyst).getByRole("button", {
        name: /^Actions for .*Only organization owners and admins/,
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Only organization owners and admins/),
    ).toBeInTheDocument()
  })

  it("keeps an address typed before the roster lands inside the guard", async () => {
    // The default workspace is part of the seed; what the operator has already
    // typed is not. Seeding the fields as they stand when the roster answers
    // made the guard forget an address typed in the meantime, and Escape then
    // closed without asking.
    let release = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
      workspacesGate: gate,
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")

    // Now the roster answers and seeds the workspace default.
    release()
    expect(await screen.findByLabelText("Production")).toBeChecked()

    await user.click(screen.getByRole("button", { name: "Cancel" }))

    expect(
      await screen.findByRole("button", { name: "Discard" }),
    ).toBeInTheDocument()
  })

  it("guards a role change on the invite form, with no address typed", async () => {
    // The guard reads one snapshot of the whole draft. It read the address
    // alone, so changing the role, or unticking the seeded workspace the form
    // itself warns about, was discarded with nothing asked.
    mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await pickOption(user, "Organization role", "Admin")

    // Through Cancel: in jsdom focus lands on `<body>` after picking from a
    // `Select`, so a keystroke reaches nothing.
    await user.click(screen.getByRole("button", { name: "Cancel" }))

    expect(
      await screen.findByRole("button", { name: "Discard" }),
    ).toBeInTheDocument()
  })

  it("guards an unticked workspace on the invite form, and reopens clean", async () => {
    mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    // Seeded once the roster answers, which is after mount: unticking it is a
    // change, and the seed it is compared against is the ticked default.
    const production = await screen.findByLabelText("Production")
    expect(production).toBeChecked()
    await user.click(production)

    await user.keyboard("{Escape}")
    await user.click(await screen.findByRole("button", { name: "Discard" }))

    // And the roster landing is not itself a change: the reopened form is
    // clean, so Escape closes it rather than asking.
    await user.click(screen.getByRole("button", { name: "Invite member" }))
    await screen.findByLabelText("Production")
    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })

  it("invites a member by email and shows the accept link when the send did not go out", async () => {
    const requests = mockApi({ members: [OWNER] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    // Scoped: the trigger and the submit say the same thing, which is the label
    // rule, so an unscoped press is ambiguous.
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    const post = requests.find(
      (request) =>
        request.method === "POST" && request.url.includes("member-invitations"),
    )
    expect(post?.body).toMatchObject({
      email: "ada@example.com",
      role: "member",
    })

    // mail_sent is false in the mocked response, which with a transport
    // configured means the send itself failed. The dialog says the email did
    // not go out rather than claiming it did, and the link the server left
    // relative is made absolute so it can be pasted anywhere.
    expect(
      await screen.findByText(/Otari did not send the email/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        `${window.location.origin}${window.location.pathname}#/accept-invitation?token=abc123`,
      ),
    ).toBeInTheDocument()
  })

  it("confirms the send, and offers no link, when the email went out", async () => {
    // A delivered link goes to the invitee's mailbox alone, so the server
    // returns none. The acknowledgement is one way out of two here, since a
    // delivered invitation leaves nothing behind that only this dialog holds.
    mockApi({
      members: [OWNER],
      inviteResult: {
        invitation_id: "invitation-1",
        organization_member_id: "invited-membership",
        email: "ada@example.com",
        role: "member",
        status: "invited",
        mail_sent: true,
        accept_link: null,
        expires_at: "2026-01-08T00:00:00+00:00",
        created_at: "2026-01-01T00:00:00+00:00",
      },
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    const sent = await screen.findByText(
      /An email with an accept link was sent/,
    )
    expect(within(sent).getByText("ada@example.com")).toBeInTheDocument()
    expect(screen.queryByText(/Otari did not send the email/)).toBeNull()
    expect(screen.queryByText(/#\/accept-invitation/)).toBeNull()

    const dialog = screen.getByRole("dialog")
    expect(
      within(dialog).getByRole("heading", { name: "Invitation" }),
    ).toBeInTheDocument()
    expect(
      within(dialog).getByRole("button", { name: "Done" }),
    ).toBeInTheDocument()
    expect(within(dialog).queryByRole("button", { name: "Cancel" })).toBeNull()

    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })

  it("says the invitee finds the invitation by signing in when no link comes back", async () => {
    // Where anyone can create an organization, the server returns an unsent
    // link to an operator alone, since opening it accepts for the invitee. A
    // failed send to a non-operator's invitee therefore leaves nothing to share.
    mockApi({
      members: [OWNER],
      context: organizationContext({ deployment_operator: false }),
      inviteResult: {
        invitation_id: "invitation-1",
        organization_member_id: "invited-membership",
        email: "ada@example.com",
        role: "member",
        status: "invited",
        mail_sent: false,
        accept_link: null,
        expires_at: "2026-01-08T00:00:00+00:00",
        created_at: "2026-01-01T00:00:00+00:00",
      },
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, {
      mail: "delivers",
      open_signup: true,
    })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText("Email addresses"), "ada@example.com")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    expect(
      await screen.findByText(/will find the invitation once they/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Share this link/)).toBeNull()
    expect(screen.queryByText(/#\/accept-invitation/)).toBeNull()

    // Nothing is shown only here, so the dialog dismisses like any other.
    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })

  it("invites several addresses in one call and reports each one", async () => {
    const invitation = (email: string, mailSent: boolean) => ({
      invitation_id: `invitation-${email}`,
      organization_member_id: `membership-${email}`,
      email,
      role: "member",
      status: "invited",
      mail_sent: mailSent,
      accept_link: mailSent ? null : `/#/accept-invitation?token=${email}`,
      expires_at: "2026-01-08T00:00:00+00:00",
      created_at: "2026-01-01T00:00:00+00:00",
    })
    const requests = mockApi({
      members: [OWNER],
      workspaces: [workspace({ id: "ws-1", name: "Production" })],
      bulkInviteResult: {
        invited: [
          invitation("ada@example.com", true),
          invitation("bob@example.com", false),
        ],
        failed: [{ email: "taken@example.com", detail: "Already a member" }],
      },
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await screen.findByLabelText("Production")
    await user.type(
      screen.getByLabelText("Email addresses"),
      "ada@example.com, taken@example.com{Enter}bob@example.com",
    )
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite 3 members",
      }),
    )

    expect(await screen.findByText(/Invited 2 of 3/)).toBeInTheDocument()
    const posts = requests.filter(
      (request) =>
        request.method === "POST" && request.url.includes("member-invitations"),
    )
    // One request, carrying the role and workspaces for every address.
    expect(posts).toHaveLength(1)
    expect(posts[0].url).toContain("/member-invitations/bulk")
    expect(posts[0].body).toEqual({
      emails: ["ada@example.com", "taken@example.com", "bob@example.com"],
      role: "member",
      workspace_assignments: [{ workspace_id: "ws-1", role: "member" }],
    })
    expect(screen.getByText("Already a member")).toBeInTheDocument()
    expect(screen.getByText("Email sent.")).toBeInTheDocument()
    // Only the address whose email did not go out gets a link to share.
    expect(
      screen.getByText(
        `${window.location.origin}${window.location.pathname}#/accept-invitation?token=bob@example.com`,
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/token=ada@example.com/)).toBeNull()
  })

  it("says how the invitee joins when mail cannot be sent", async () => {
    mockApi({ members: [OWNER] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "none" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    expect(
      screen.getByText(
        /an accept link to share, or accepting once they sign in/,
      ),
    ).toBeInTheDocument()
  })

  it("says the email will be sent when mail is configured", async () => {
    mockApi({ members: [OWNER] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    expect(
      screen.getByText(/An email with an accept link is sent here/),
    ).toBeInTheDocument()
  })

  it("offers Revoke instead of Remove for an invited row, and revokes through the invitation endpoint", async () => {
    const invited = organizationMember({
      organization_member_id: "invited-membership",
      user_id: "cccccccc-0000-0000-0000-000000000000",
      email: "pending@example.com",
      full_name: null,
      role: "member",
      status: "invited",
      invitation_id: "invitation-1",
    })
    const requests = mockApi({ members: [OWNER, invited] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("pending@example.com")
    const row = rowFor("pending@example.com")
    expect(await findRowMenuItem(user, /^Remove/, row)).toBeNull()
    await pressRowAction(user, /^Revoke invitation…/, row)
    await user.click(screen.getByRole("button", { name: "Revoke invitation" }))

    const revoke = requests.find((request) => request.method === "DELETE")
    expect(revoke?.url).toContain(
      `${API_ROOT}/organizations/me/member-invitations/invitation-1`,
    )
  })

  it("reissues a lost link and shows the new one to share", async () => {
    const invited = organizationMember({
      organization_member_id: "invited-membership",
      user_id: "cccccccc-0000-0000-0000-000000000000",
      email: "pending@example.com",
      full_name: null,
      status: "invited",
      invitation_id: "invitation-1",
      invitation_expires_at: "2999-01-01T00:00:00+00:00",
    })
    const requests = mockApi({ members: [OWNER, invited] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("pending@example.com")
    const row = rowFor("pending@example.com")
    expect(within(row).getByText("INVITED")).toBeInTheDocument()
    await pressRowAction(user, /^Reissue invitation/, row)

    const reissue = requests.find((request) => request.method === "POST")
    expect(reissue?.url).toContain(
      `${API_ROOT}/organizations/me/member-invitations/invitation-1/reissue`,
    )
    expect(
      await screen.findByRole("dialog", { name: "Invitation reissued" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        `${window.location.origin}${window.location.pathname}#/accept-invitation?token=abc123`,
      ),
    ).toBeInTheDocument()
  })

  it("shows an invitation that expired, with Reissue and Revoke still on offer", async () => {
    // Opening an expired link records the expiry, and the row then offered
    // Edit and Remove with nothing saying the link was dead.
    const expired = organizationMember({
      organization_member_id: "invited-membership",
      user_id: "cccccccc-0000-0000-0000-000000000000",
      email: "late@example.com",
      full_name: null,
      status: "invited",
      invitation_id: "invitation-1",
      invitation_expires_at: "2020-01-01T00:00:00+00:00",
    })
    mockApi({ members: [OWNER, expired] })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("late@example.com")
    const row = rowFor("late@example.com")
    expect(within(row).getByText("INVITE EXPIRED")).toBeInTheDocument()
    expect(
      await getRowMenuItem(user, /^Revoke invitation…/, row),
    ).not.toHaveAttribute("aria-disabled", "true")
    await user.keyboard("{Escape}")
    expect(
      await getRowMenuItem(user, /^Reissue invitation/, row),
    ).not.toHaveAttribute("aria-disabled", "true")
    await user.keyboard("{Escape}")
    expect(await findRowMenuItem(user, /^Edit/, row)).toBeNull()
  })

  it("says when the email was held back by the invitation mail limit", async () => {
    mockApi({
      inviteResult: {
        invitation_id: "invitation-1",
        organization_member_id: "invited-membership",
        email: "new@example.com",
        role: "member",
        status: "invited",
        mail_sent: false,
        mail_limited: true,
        accept_link: "/#/accept-invitation?token=abc123",
        expires_at: "2026-01-08T00:00:00+00:00",
        created_at: "2026-01-01T00:00:00+00:00",
      },
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await user.click(
      await screen.findByRole("button", { name: "Invite member" }),
    )
    await user.type(screen.getByLabelText(/Email addresses/), "new@example.com")
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Invite member",
      }),
    )

    expect(
      await screen.findByText(/had its share of invitation emails for today/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        `${window.location.origin}${window.location.pathname}#/accept-invitation?token=abc123`,
      ),
    ).toBeInTheDocument()
  })

  it("asks for a page of the roster rather than walking it", async () => {
    const requests = mockApi({
      members: Array.from({ length: 30 }, (_, index) =>
        organizationMember({
          organization_member_id: `member-${index}`,
          user_id: `user-${index}`,
          full_name: `Member ${String(index).padStart(2, "0")}`,
        }),
      ),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Member 00")
    // The window's worth, not the roster: 24 is the last of a page of 25.
    expect(screen.getByText("Member 24")).toBeInTheDocument()
    expect(screen.queryByText("Member 25")).toBeNull()
    await waitFor(() => {
      expect(
        requests.some((request) =>
          request.url.includes("/organizations/me/members?skip=0&limit=25"),
        ),
      ).toBe(true)
    })
  })

  it("pages the roster without reading the rest", async () => {
    const user = userEvent.setup()
    const requests = mockApi({
      members: Array.from({ length: 30 }, (_, index) =>
        organizationMember({
          organization_member_id: `member-${index}`,
          user_id: `user-${index}`,
          full_name: `Member ${String(index).padStart(2, "0")}`,
        }),
      ),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Member 00")
    await user.click(screen.getByRole("button", { name: "Next page, members" }))

    await waitFor(() => {
      expect(
        requests.some((request) =>
          request.url.includes("/organizations/me/members?skip=25&limit=25"),
        ),
      ).toBe(true)
    })
    expect(await screen.findByText("Member 25")).toBeInTheDocument()
  })

  it("reads the roster alone, and the rest only when the editor opens", async () => {
    const requests = mockApi({
      context: organizationContext({ deployment_operator: true }),
      members: [ANALYST],
      workspaces: [workspace()],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Analyst")

    const read = (path: string) =>
      requests.some(
        (request) => request.method === "GET" && request.url.includes(path),
      )
    await waitFor(() => {
      expect(read(`${API_ROOT}/organizations/me/members`)).toBe(true)
    })
    expect(read(`${API_ROOT}/users`)).toBe(false)
    expect(read(`${API_ROOT}/scoped-budgets`)).toBe(false)
    expect(read(`${API_ROOT}/budgets`)).toBe(false)
  })

  it("shows what a member may call and what they have spent", async () => {
    // Both read off the gateway's `users` row, reached through the membership's
    // `attribution_user_id`. The roster is the only place they are now, so a
    // regression here is a capability that quietly disappeared with the page
    // these columns replaced.
    mockApi({
      members: [OWNER, ANALYST],
      users: [
        user({
          user_id: ANALYST.attribution_user_id as string,
          allowed_models: ["openai:gpt-4o"],
          spend: 12.5,
          reserved: 2.25,
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    // Awaited rather than read synchronously: these two columns are the
    // deployment operator's and render once the organization context says the
    // caller is one, which can be a paint after the roster itself.
    expect(
      await within(rowFor("Analyst")).findByText("Selected models"),
    ).toBeInTheDocument()
    const row = rowFor("Analyst")
    expect(within(row).getByText("$12.50")).toBeInTheDocument()
    expect(within(row).getByText("$2.25 in flight")).toBeInTheDocument()
  })

  it("marks a member admitted through the organization's own connection", async () => {
    mockApi({
      members: [
        OWNER,
        organizationMember({
          organization_member_id: "sso-membership",
          user_id: "dddddddd-0000-0000-0000-000000000000",
          attribution_user_id: "dddddddd-0000-0000-0000-000000000000",
          full_name: "Ada Lovelace",
          email: null,
          is_sso_account: true,
          role: "member",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Ada Lovelace")

    expect(within(rowFor("Ada Lovelace")).getByText("SSO")).toBeInTheDocument()
  })

  it("leaves an address-less member unmarked when they are not an SSO account", async () => {
    // The unclaimed operator identity holds no address either, so the mark
    // follows the account shape rather than the empty address.
    mockApi({ members: [OWNER] })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Operator")

    expect(
      within(rowFor("Operator")).queryByText("SSO"),
    ).not.toBeInTheDocument()
  })

  it("leaves an SSO member who has since set an address unmarked", async () => {
    // Their address heads the row because they have no name, so the mark would
    // stand in for something already on screen.
    mockApi({
      members: [
        OWNER,
        organizationMember({
          organization_member_id: "named-later-membership",
          user_id: "ffffffff-0000-0000-0000-000000000000",
          attribution_user_id: "ffffffff-0000-0000-0000-000000000000",
          full_name: null,
          email: "ada@acme.test",
          is_sso_account: true,
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("ada@acme.test")
    const row = rowFor("ada@acme.test")

    expect(within(row).queryByText("SSO")).not.toBeInTheDocument()
  })

  it("shows a member's address rather than the mark when they hold one", async () => {
    mockApi({
      members: [
        OWNER,
        organizationMember({
          organization_member_id: "addressed-membership",
          user_id: "eeeeeeee-0000-0000-0000-000000000000",
          attribution_user_id: "eeeeeeee-0000-0000-0000-000000000000",
          full_name: "Grace Hopper",
          email: "grace@example.com",
          role: "member",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Grace Hopper")
    const row = rowFor("Grace Hopper")

    expect(within(row).getByText("grace@example.com")).toBeInTheDocument()
    expect(within(row).queryByText("SSO")).not.toBeInTheDocument()
  })

  it("leaves the spend cells empty for a member with no spend row", async () => {
    // An invited member before any key was issued has no `users` row, so
    // there is nothing to report. Empty rather than zero: zero would claim they
    // are on the gateway and have spent nothing.
    mockApi({
      members: [
        OWNER,
        organizationMember({
          organization_member_id: "pending-membership",
          user_id: "cccccccc-0000-0000-0000-000000000000",
          attribution_user_id: null,
          full_name: "Pending",
          role: "member",
        }),
      ],
      users: [],
    })
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Pending")
    const row = rowFor("Pending")
    expect(within(row).queryByText("All models")).not.toBeInTheDocument()
    expect(await findRowMenuItem(user, /^Block/, row)).toBeNull()
  })

  it("blocks a member through their spend row, not their membership", async () => {
    // Blocking stops their keys without touching the membership, which is what
    // makes it a different act from Remove one column over.
    const requests = mockApi({
      members: [OWNER, ANALYST],
      users: [
        user({
          user_id: ANALYST.attribution_user_id as string,
          blocked: false,
        }),
      ],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    // Block lives in the Actions column but reads the spend row, so like the
    // two operator-only columns it arrives with the organization context.
    await pressRowAction(actor, /^Block/, rowFor("Analyst"))

    const patch = requests.find(
      (r) => r.method === "PATCH" && r.url.includes(`${API_ROOT}/users/`),
    )
    expect(patch?.body).toEqual({ blocked: true })
  })

  it("undoes a block from its toast", async () => {
    const requests = mockApi({
      members: [OWNER, ANALYST],
      users: [
        user({
          user_id: ANALYST.attribution_user_id as string,
          blocked: false,
        }),
      ],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Block/, rowFor("Analyst"))
    expect(await screen.findByText("Member blocked")).toBeInTheDocument()
    await actor.click(screen.getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(
        requests
          .filter(
            (r) => r.method === "PATCH" && r.url.includes(`${API_ROOT}/users/`),
          )
          .map((r) => r.body),
      ).toEqual([{ blocked: true }, { blocked: false }]),
    )
  })

  it("keeps a horizontal swipe past the workspace table's edge inside it", async () => {
    mockApi({ members: [OWNER, ANALYST], workspaces: [workspace()] })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByRole("dialog", { name: "Edit member" })

    // jsdom lays nothing out, so the table's own container is the only reachable
    // expression of "this table scrolls sideways and stops at its edge" rather
    // than chaining a swipe into browser history.
    expect(screen.getByText("Workspace access").nextElementSibling).toHaveClass(
      "overflow-x-auto",
      "overscroll-x-contain",
    )
  })

  it("opens the member editor in a dialog, naming the member", async () => {
    mockApi({ members: [OWNER, ANALYST], workspaces: [workspace()] })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))

    const dialog = await screen.findByRole("dialog", { name: "Edit member" })
    expect(within(dialog).getByText("Workspace access")).toBeInTheDocument()
  })

  it("says an organization admin is a member of every workspace, whatever is ticked", async () => {
    mockApi({
      members: [OWNER, { ...ANALYST, role: "admin" }],
      workspaces: [workspace()],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    const dialog = await screen.findByRole("dialog", { name: "Edit member" })
    expect(dialog).toHaveTextContent(
      /An organization admin is a member of every workspace and manages it, ticked or not/,
    )
  })

  it("names every workspace as an organization admin's, with the limits they have", async () => {
    mockApi({
      members: [OWNER, { ...ANALYST, role: "admin" }],
      workspaces: [
        workspace({ id: "ws-1", name: "Production" }),
        workspace({ id: "ws-2", name: "Research" }),
        workspace({ id: "ws-3", name: "Staging" }),
      ],
      workspaceMembers: Object.fromEntries(
        ["ws-1", "ws-2", "ws-3"].map((id) => [
          id,
          [workspaceMember({ id: `in-${id}`, user_id: ANALYST.user_id ?? "" })],
        ]),
      ),
      scopedBudgets: [
        scopedBudget({
          scope_type: "workspace_member",
          scope_id: "in-ws-1",
          max_budget: 40,
        }),
        // A limit on tokens alone has no dollar amount.
        scopedBudget({
          scope_type: "workspace_member",
          scope_id: "in-ws-3",
          max_budget: null,
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    expect(rowFor("Analyst")).toHaveTextContent(
      /Every workspace·Production\$40\.00·Staging/,
    )
    expect(rowFor("Analyst")).not.toHaveTextContent(/Research/)
  })

  it("leaves the organization-admin line out for a member", async () => {
    mockApi({ members: [OWNER, ANALYST], workspaces: [workspace()] })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    const dialog = await screen.findByRole("dialog", { name: "Edit member" })
    expect(dialog).not.toHaveTextContent(/is a member of every workspace/)
  })

  it("warns that making someone a workspace viewer stops their keys there", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      workspaces: [workspace()],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    const dialog = await screen.findByRole("dialog", { name: "Edit member" })
    expect(dialog).not.toHaveTextContent(/stop working/)
    await pickOption(actor, "Workspace role in Default Workspace", "Viewer")
    expect(dialog).toHaveTextContent(
      "The API keys they created for themselves in Default Workspace stop working.",
    )
  })

  it("warns that taking someone out of a workspace turns off their keys there", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      workspaces: [workspace()],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    const dialog = await screen.findByRole("dialog", { name: "Edit member" })
    expect(dialog).not.toHaveTextContent(/stay off/)
    await actor.click(
      within(dialog).getByRole("checkbox", { name: "Default Workspace" }),
    )
    expect(dialog).toHaveTextContent(
      "Their API keys in Default Workspace stop working, and stay off if they are added back.",
    )
  })

  it("edits model access, workspace membership and the workspace budget in one save", async () => {
    // One control over three tables underneath, so this asserts all three
    // writes land from a single save, and that the ceiling is written against
    // the membership rather than the person.
    const requests = mockApi({
      members: [OWNER, ANALYST],
      users: [
        user({
          user_id: ANALYST.attribution_user_id as string,
          allowed_models: ANALYST_ACCESS,
        }),
      ],
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
      budgets: [
        budget({ budget_id: "bud-small", name: "Small", max_budget: 50 }),
        budget({ budget_id: "bud-large", name: "Large", max_budget: 125 }),
      ],
      scopedBudgets: [
        scopedBudget({
          id: "ceiling-1",
          scope_type: "workspace_member",
          scope_id: "membership-1",
          budget_id: "bud-small",
          max_budget: 50,
        }),
      ],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    const row = rowFor("Analyst")
    await pressRowAction(actor, /^Edit member…/, row)
    await screen.findByText("Workspace access")

    // Already in Default Workspace on the Small budget; move to Large and join
    // Bravo. A budget is picked, never an amount: the figure is the budget's.
    await pickOption(actor, "Budget in Default Workspace", "Large")
    await actor.click(screen.getByLabelText("Bravo"))
    await actor.click(screen.getByRole("button", { name: "Save" }))

    // All three writes land from the one save. Model access goes to the spend
    // row the membership is joined to, and it is the third table the editor
    // touches: without this the title would be claiming it without proof.
    const access = requests.find(
      (r) => r.method === "PATCH" && r.url.includes(`${API_ROOT}/users/`),
    )
    expect(access?.body).toEqual({
      allowed_models: ANALYST_ACCESS,
      allowed_tools: null,
    })

    const join = requests.find(
      (r) =>
        r.method === "POST" &&
        r.url.includes(`${API_ROOT}/workspaces/${SECOND}/members/`),
    )
    expect(join).toBeDefined()

    const ceiling = requests.find(
      (r) =>
        r.method === "PATCH" &&
        r.url.includes(`${API_ROOT}/scoped-budgets/ceiling-1`),
    )
    expect(ceiling?.body).toEqual({ budget_id: "bud-large" })

    // The ordering, not just the presence of both: a ceiling names a membership,
    // so a workspace just joined has no id to name until the server answers.
    // Asserting the sequence is the point of testing the two together.
    expect(requests.indexOf(join!)).toBeLessThan(requests.indexOf(ceiling!))
  })

  it("keeps a member's search tools through an edit that changes only a budget", async () => {
    // Every save resends the member's lists, so an editor that lost the tool
    // list on the way in would clear the grant without anyone touching it.
    const requests = mockApi({
      members: [OWNER, ANALYST],
      users: [
        user({
          user_id: ANALYST.attribution_user_id as string,
          allowed_models: ANALYST_ACCESS,
          allowed_tools: ["exa-search"],
        }),
      ],
      workspaces: [workspace()],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
      budgets: [
        budget({ budget_id: "bud-small", name: "Small", max_budget: 50 }),
        budget({ budget_id: "bud-large", name: "Large", max_budget: 125 }),
      ],
      scopedBudgets: [
        scopedBudget({
          id: "ceiling-1",
          scope_type: "workspace_member",
          scope_id: "membership-1",
          budget_id: "bud-small",
          max_budget: 50,
        }),
      ],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")
    await pickOption(actor, "Budget in Default Workspace", "Large")
    await actor.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(
        requests.find(
          (r) => r.method === "PATCH" && r.url.includes(`${API_ROOT}/users/`),
        )?.body,
      ).toEqual({
        allowed_models: ANALYST_ACCESS,
        allowed_tools: ["exa-search"],
      }),
    )
  })

  it("marks the deployment's own budgets when the picker holds a tenant's too", async () => {
    // An operator's list carries both, and which one a ceiling names decides who
    // can move it: the deployment's is nobody's to edit from a tenant, a
    // tenant's is that tenant's. Unmarked, the two read alike.
    mockApi({
      members: [OWNER, ANALYST],
      users: [user({ user_id: ANALYST.attribution_user_id as string })],
      workspaces: [workspace()],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
      context: organizationContext({ deployment_operator: true }),
      budgets: [
        budget({ budget_id: "bud-deployment", name: "Team standard" }),
        budget({
          budget_id: "bud-tenant",
          name: "Tenant cap",
          organization_id: "33333333-3333-3333-3333-333333333333",
        }),
      ],
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")

    await actor.click(selectTrigger("Budget in Default Workspace"))
    expect(
      await screen.findByRole("option", {
        name: "Team standard (deployment)",
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("option", { name: "Tenant cap" }),
    ).toBeInTheDocument()
  })
})

describe("OrganizationMembersPage for a tenant who does not operate the deployment", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it.each([
    ["an operator", true],
    ["an organization owner who is not one", false],
  ])(
    "tells %s whose pages Settings and Accounts are",
    async (_who, operator) => {
      mockApi({
        members: [OWNER],
        context: organizationContext({ deployment_operator: operator }),
      })
      renderPage(<OrganizationMembersPage />)

      expect(
        await screen.findByText(
          /which belong to whoever operates the gateway\./,
        ),
      ).toBeInTheDocument()
    },
  )

  it("asks for none of the deployment-wide reads", async () => {
    const requests = mockApi({
      members: [OWNER, ANALYST],
      context: organizationContext({ deployment_operator: false }),
    })
    renderPage(<OrganizationMembersPage />)

    // The roster having painted is what proves the page got as far as fetching,
    // so an empty list below is a decision not to ask rather than a page that
    // asked for nothing at all.
    await screen.findByText("Analyst")
    expect(
      requests.some((r) =>
        r.url.includes(`${API_ROOT}/organizations/me/members`),
      ),
    ).toBe(true)
    for (const path of [
      `${API_ROOT}/users`,
      `${API_ROOT}/budgets`,
      `${API_ROOT}/scoped-budgets`,
    ]) {
      expect(
        requests.filter((r) => r.method === "GET" && r.url.includes(path)),
      ).toHaveLength(0)
    }
  })

  it("drops the columns those reads fed, rather than emptying them", async () => {
    // An em dash here would be indistinguishable from the em dash this table
    // already shows for a member with no gateway identity yet, so the columns go.
    mockApi({
      members: [OWNER, ANALYST],
      context: organizationContext({ deployment_operator: false }),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    // "Spend" is still a column and is withheld by id. Model access is not a
    // column any more, it reads under the member's name, so what is asserted
    // here is the marker itself rather than a header that no longer exists.
    expect(screen.queryAllByText("All models")).toHaveLength(0)
    expect(screen.queryByText("Spend")).not.toBeInTheDocument()
    // What is theirs stays.
    expect(screen.getByText("Organization role")).toBeInTheDocument()
    expect(screen.getByText("Workspaces")).toBeInTheDocument()
  })

  it("reports no refusal, which is the symptom this fixes", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      context: organizationContext({ deployment_operator: false }),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    expect(
      screen.queryByText(/requires deployment operator access/i),
    ).not.toBeInTheDocument()
  })

  it("sets a member's ceiling on the organization's surface", async () => {
    const requests = mockApi({
      members: [OWNER, ANALYST],
      workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
      organizationBudgets: [
        budget({ budget_id: "org-bud", name: "Team cap", max_budget: 40 }),
      ],
      // A provider-scoped ceiling on the same membership, already on the budget
      // being picked. Mistaken for the membership's own, it would skip the write.
      scopedBudgets: [
        scopedBudget({
          id: "provider-ceiling",
          scope_type: "workspace_member",
          scope_id: "membership-1",
          provider_key_id: "provider-key-1",
          budget_id: "org-bud",
        }),
      ],
      context: organizationContext({ deployment_operator: false }),
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")
    await pickOption(actor, "Budget in Default Workspace", "Team cap")
    await actor.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(
        requests.find(
          (r) =>
            r.method === "POST" &&
            r.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
        )?.body,
      ).toEqual({
        scope_type: "workspace_member",
        scope_id: "membership-1",
        budget_id: "org-bud",
      }),
    )
    expect(
      requests.some((r) => r.url.includes(`${API_ROOT}/scoped-budgets`)),
    ).toBe(false)
  })

  it("keeps a deployment-set ceiling visible to an organization owner", async () => {
    // A ceiling on a budget the organization does not own is enforcing, so the
    // picker names it rather than showing "No ceiling" over it.
    mockApi({
      members: [OWNER, ANALYST],
      workspaces: [workspace()],
      workspaceMembers: {
        "44444444-4444-4444-4444-444444444444": [
          workspaceMember({
            id: "membership-1",
            user_id: ANALYST.user_id as string,
            role: "member",
          }),
        ],
      },
      scopedBudgets: [
        scopedBudget({
          id: "ceiling-1",
          scope_type: "workspace_member",
          scope_id: "membership-1",
          budget_id: "deployment-bud",
          max_budget: 50,
        }),
      ],
      context: organizationContext({ deployment_operator: false }),
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")
    expect(selectTrigger("Budget in Default Workspace")).toHaveTextContent(
      "Set by the deployment",
    )
  })

  describe("adding someone to a workspace with a default budget", () => {
    const TEAM_DEFAULT = workspaceBudgetDefault({
      id: "bravo-default",
      workspace_id: SECOND,
      budget_id: "team-bud",
      name: "Team default",
    })

    function mockJoin(
      gate?: Promise<void>,
      kept?: Record<string, string>,
      defaultsFailFor?: string[],
    ) {
      return mockApi({
        members: [OWNER, ANALYST],
        workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
        workspaceMembers: {
          "44444444-4444-4444-4444-444444444444": [
            workspaceMember({
              id: "membership-1",
              user_id: ANALYST.user_id as string,
              role: "member",
            }),
          ],
        },
        organizationBudgets: [
          budget({ budget_id: "team-bud", name: "Team default" }),
          budget({ budget_id: "big-bud", name: "Big", max_budget: 500 }),
        ],
        workspaceDefaults: { [SECOND]: [TEAM_DEFAULT] },
        defaultsGate: gate,
        keptCeilings: kept,
        defaultsFailFor,
        context: organizationContext({ deployment_operator: false }),
      })
    }

    const ceilingWrites = (requests: Request[]) =>
      requests.filter(
        (r) =>
          r.method !== "GET" &&
          r.url.includes(`${API_ROOT}/organizations/me/spend-ceilings`),
      )

    async function joinBravo(actor: ReturnType<typeof userEvent.setup>) {
      await screen.findByText("Analyst")
      await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
      await screen.findByText("Workspace access")
      await actor.click(screen.getByLabelText("Bravo"))
    }

    async function save(actor: ReturnType<typeof userEvent.setup>) {
      await actor.click(screen.getByRole("button", { name: "Save" }))
      await waitFor(() =>
        expect(screen.queryByText("Workspace access")).not.toBeInTheDocument(),
      )
    }

    it("keeps the budget joining gave them", async () => {
      const requests = mockJoin()
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      expect(selectTrigger("Budget in Bravo")).toHaveTextContent(
        /Team default.*\(workspace default\)/,
      )
      await save(actor)

      expect(
        requests.some(
          (r) =>
            r.method === "POST" &&
            r.url.includes(`${API_ROOT}/workspaces/${SECOND}/members/`),
        ),
      ).toBe(true)
      expect(ceilingWrites(requests)).toEqual([])
    })

    it("shows the default even when it arrives after the editor opens", async () => {
      let release = () => {}
      const gate = new Promise<void>((resolve) => {
        release = resolve
      })
      const requests = mockJoin(gate)
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      release()
      await waitFor(() =>
        expect(selectTrigger("Budget in Bravo")).toHaveTextContent(
          /\(workspace default\)/,
        ),
      )
      await save(actor)

      expect(ceilingWrites(requests)).toEqual([])
    })

    it("removes it only when No ceiling is picked", async () => {
      const requests = mockJoin()
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      await pickOption(actor, "Budget in Bravo", "No ceiling")
      await save(actor)

      expect(
        ceilingWrites(requests).map((r) => [r.method, r.url.split("/").pop()]),
      ).toEqual([["DELETE", "materialized-bravo-default"]])
    })

    it("moves them onto another budget when one is picked", async () => {
      const requests = mockJoin()
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      await pickOption(actor, "Budget in Bravo", "Big")
      await save(actor)

      const writes = ceilingWrites(requests)
      expect(writes).toHaveLength(1)
      expect(writes[0]?.method).toBe("PATCH")
      expect(writes[0]?.url).toContain("materialized-bravo-default")
      expect(writes[0]?.body).toEqual({ budget_id: "big-bud" })
    })

    it("puts a returning member on the budget the dialog showed", async () => {
      // Joining gives a returning member back the ceiling they had, which the
      // dialog cannot know about; the save makes it the budget the row showed.
      const requests = mockJoin(undefined, { [SECOND]: "big-bud" })
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      expect(selectTrigger("Budget in Bravo")).toHaveTextContent(
        /Team default.*\(workspace default\)/,
      )
      await save(actor)

      const writes = ceilingWrites(requests)
      expect(writes).toHaveLength(1)
      expect(writes[0]?.method).toBe("PATCH")
      expect(writes[0]?.url).toContain(`kept-${SECOND}`)
      expect(writes[0]?.body).toEqual({ budget_id: "team-bud" })
    })

    it("writes a loaded default when another workspace's default fails to read", async () => {
      const requests = mockJoin(undefined, { [SECOND]: "big-bud" }, [
        "44444444-4444-4444-4444-444444444444",
      ])
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      await save(actor)

      const writes = ceilingWrites(requests)
      expect(writes).toHaveLength(1)
      expect(writes[0]?.body).toEqual({ budget_id: "team-bud" })
    })

    it("removes a returning member's ceiling where the workspace has no default", async () => {
      // Read and empty is known; another workspace's failed read does not
      // make this one unknown.
      const requests = mockApi({
        members: [OWNER, ANALYST],
        workspaces: [workspace(), workspace({ id: SECOND, name: "Bravo" })],
        workspaceMembers: {
          "44444444-4444-4444-4444-444444444444": [
            workspaceMember({
              id: "membership-1",
              user_id: ANALYST.user_id as string,
              role: "member",
            }),
          ],
        },
        organizationBudgets: [
          budget({ budget_id: "big-bud", name: "Big", max_budget: 500 }),
        ],
        workspaceDefaults: { [SECOND]: [] },
        keptCeilings: { [SECOND]: "big-bud" },
        defaultsFailFor: ["44444444-4444-4444-4444-444444444444"],
        context: organizationContext({ deployment_operator: false }),
      })
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      expect(selectTrigger("Budget in Bravo")).toHaveTextContent("No ceiling")
      await save(actor)

      expect(
        ceilingWrites(requests).map((r) => [r.method, r.url.split("/").pop()]),
      ).toEqual([["DELETE", `kept-${SECOND}`]])
    })

    it("leaves a returning member's deployment-set ceiling alone", async () => {
      const requests = mockJoin(undefined, { [SECOND]: "deployment-bud" })
      const actor = userEvent.setup()
      renderPage(<OrganizationMembersPage />)

      await joinBravo(actor)
      await save(actor)

      expect(ceilingWrites(requests)).toEqual([])
    })
  })

  it("withholds model access in the editor rather than denying it exists", async () => {
    // `spendRow` comes from `useUsers(operates)`, so for this caller it is
    // always undefined. Ungated, the editor falls to "No spend row yet", which
    // states as fact something the page never read: the same confusion the
    // roster's member cell is gated to avoid, one surface along.
    mockApi({
      members: [OWNER, ANALYST],
      workspaces: [workspace()],
      context: organizationContext({ deployment_operator: false }),
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")

    expect(screen.queryByText(/Model access/)).not.toBeInTheDocument()
    expect(screen.queryByText(/No spend row yet/)).not.toBeInTheDocument()
  })

  it("shows an operator both, so the case above is not vacuous", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      users: [user({ user_id: ANALYST.attribution_user_id as string })],
      workspaces: [workspace()],
      context: organizationContext({ deployment_operator: true }),
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")

    expect(screen.getByText(/Model access/)).toBeInTheDocument()
    expect(screen.getByText(/changes only this person/)).toBeInTheDocument()
  })

  it("keeps Save off while the tool access names no tool to select", async () => {
    // Save would otherwise stay on and do nothing: the save itself refuses an
    // unfinished tool list.
    mockApi({
      members: [OWNER, ANALYST],
      users: [user({ user_id: ANALYST.attribution_user_id as string })],
      workspaces: [workspace()],
      context: organizationContext({ deployment_operator: true }),
    })
    const actor = userEvent.setup()
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    await pressRowAction(actor, /^Edit member…/, rowFor("Analyst"))
    await screen.findByText("Workspace access")

    await actor.click(screen.getByRole("button", { name: "No tool" }))
    expect(screen.getByRole("button", { name: "Save" })).toBeEnabled()
    await actor.click(screen.getByRole("button", { name: "Selected tools" }))
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled()
  })

  it("still shows the columns to an operator, so the case above is not vacuous", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      users: [user({ user_id: ANALYST.attribution_user_id as string })],
      context: organizationContext({ deployment_operator: true }),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    expect((await screen.findAllByText("All models")).length).toBeGreaterThan(0)
    expect(screen.getByText("Spend")).toBeInTheDocument()
  })

  it("asks the server for the removed memberships when the Removed tab is pressed", async () => {
    const actor = userEvent.setup()
    const requests = mockApi({
      members: [OWNER, ANALYST],
      endedMembers: [
        organizationMember({
          ...ANALYST,
          organization_member_id: "gone-membership",
          full_name: "Gone",
          status: "suspended",
          ended_reason: "removed_by_admin",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Analyst")

    await actor.click(screen.getByRole("button", { name: "Removed" }))

    await screen.findByText("Gone")
    expect(screen.queryByText("Analyst")).not.toBeInTheDocument()
    expect(screen.getByText("Removed by an owner or admin")).toBeInTheDocument()
    expect(
      requests.some(
        (request) =>
          request.method === "GET" &&
          request.url.includes("/organizations/me/members") &&
          request.url.includes("ended=removed_by_admin"),
      ),
    ).toBe(true)
  })

  it("offers one tab per way a membership ends", async () => {
    mockApi({ members: [OWNER, ANALYST] })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    expect(
      screen.getByRole("button", { name: "In the organization" }),
    ).toBeInTheDocument()
    for (const words of Object.values(ENDED_REASONS)) {
      expect(
        screen.getByRole("button", { name: words.label }),
      ).toBeInTheDocument()
    }
  })

  it("shows each ended tab only the memberships that ended its way", async () => {
    const actor = userEvent.setup()
    const requests = mockApi({
      members: [OWNER],
      endedMembers: [
        organizationMember({
          ...ANALYST,
          organization_member_id: "removed-membership",
          full_name: "Removed Person",
          status: "suspended",
          ended_reason: "removed_by_admin",
        }),
        organizationMember({
          ...ANALYST,
          organization_member_id: "declined-membership",
          full_name: "Declined Person",
          status: "suspended",
          ended_reason: "invitation_declined",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Operator")

    await actor.click(screen.getByRole("button", { name: "Declined" }))

    await screen.findByText("Declined Person")
    expect(screen.queryByText("Removed Person")).not.toBeInTheDocument()
    expect(
      requests.some(
        (request) =>
          request.method === "GET" &&
          request.url.includes("ended=invitation_declined"),
      ),
    ).toBe(true)
  })

  it("names an ended row by what ended it, not by its status", async () => {
    const actor = userEvent.setup()
    mockApi({
      members: [OWNER],
      endedMembers: [
        organizationMember({
          ...ANALYST,
          organization_member_id: "declined-membership",
          full_name: "Declined Person",
          status: "suspended",
          ended_reason: "invitation_declined",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Operator")

    await actor.click(screen.getByRole("button", { name: "Declined" }))

    await screen.findByText("Declined Person")
    expect(screen.getByText("DECLINED")).toBeInTheDocument()
    expect(screen.queryByText("SUSPENDED")).not.toBeInTheDocument()
  })

  it("says what each ended tab is empty of, in its own words", async () => {
    const actor = userEvent.setup()
    mockApi({ members: [OWNER] })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Operator")

    await actor.click(screen.getByRole("button", { name: "Revoked" }))

    expect(
      await screen.findByText("No invitation has been revoked."),
    ).toBeInTheDocument()
  })

  it("puts a removed member back through the restore route", async () => {
    const actor = userEvent.setup()
    const requests = mockApi({
      members: [OWNER],
      endedMembers: [
        organizationMember({
          ...ANALYST,
          organization_member_id: "gone-membership",
          full_name: "Gone",
          status: "suspended",
          ended_reason: "removed_by_admin",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Operator")
    await actor.click(screen.getByRole("button", { name: "Removed" }))
    await screen.findByText("Gone")

    await actor.click(
      within(rowFor("Gone")).getByRole("button", { name: /Actions for/ }),
    )
    await actor.click(screen.getByRole("menuitem", { name: /Restore/ }))

    await waitFor(() =>
      expect(
        requests.some(
          (request) =>
            request.method === "POST" &&
            request.url.endsWith(
              "/organizations/me/members/gone-membership/restore",
            ),
        ),
      ).toBe(true),
    )
  })

  it("refuses Restore for a membership nobody removed, and says why", async () => {
    const actor = userEvent.setup()
    mockApi({
      members: [OWNER],
      endedMembers: [
        organizationMember({
          ...ANALYST,
          organization_member_id: "declined-membership",
          full_name: "Declined Person",
          status: "suspended",
          ended_reason: "invitation_declined",
        }),
      ],
    })
    renderPage(<OrganizationMembersPage />)
    await screen.findByText("Operator")
    await actor.click(screen.getByRole("button", { name: "Declined" }))
    await screen.findByText("Declined Person")

    await actor.click(
      within(rowFor("Declined Person")).getByRole("button", {
        name: /Actions for/,
      }),
    )

    expect(screen.getByRole("menuitem", { name: /Restore/ })).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    expect(screen.getByText(/inviting them again/)).toBeInTheDocument()
  })

  it("offers no ended-membership tab to a member who cannot manage the organization", async () => {
    mockApi({
      members: [OWNER, ANALYST],
      context: organizationContext({ role: "viewer" }),
    })
    renderPage(<OrganizationMembersPage />)

    await screen.findByText("Analyst")
    expect(
      screen.queryByRole("button", { name: "Removed" }),
    ).not.toBeInTheDocument()
  })

  it("keeps the intro to the essentials and puts the rest behind How roles work", async () => {
    const user = userEvent.setup()
    renderPage(<OrganizationMembersPage />, { mail: "delivers" })

    await user.click(
      await screen.findByRole("button", { name: "How roles work" }),
    )
    expect(screen.getByText(/Roles are fixed\./)).toBeInTheDocument()
    expect(screen.getByText(/Settings and Accounts/)).toBeInTheDocument()
  })
})
