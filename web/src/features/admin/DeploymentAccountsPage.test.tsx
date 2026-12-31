import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  BlockedEmail,
  DeploymentUser,
  MailReadiness,
  PasswordLink,
} from "@/client"
import { DeploymentAccountsPage } from "@/features/admin/DeploymentAccountsPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  deploymentUser,
  organizationContext,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"
import {
  findRowMenuItem,
  getRowMenuItem,
  pressRowAction,
  rowMenuTriggers,
} from "@/tests/rowMenu"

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
  granted?: boolean
  isBootstrapOperator?: boolean
  hasPassword?: boolean
  signsInWithAProvider?: boolean
  profileFails?: boolean
  accounts?: DeploymentUser[]
  count?: number
  passwordLink?: PasswordLink
  blocked?: BlockedEmail[]
  blockedCount?: number
  blockedAccountCount?: number
}) {
  const granted = opts.granted ?? true
  const accounts = opts.accounts ?? [deploymentUser()]
  const requests: Request[] = []
  let blockedCount = opts.blockedCount ?? (opts.blocked ?? []).length

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    requests.push({
      url,
      method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })

    if (url.includes(`${API_ROOT}/admin/access`)) {
      return jsonResponse({
        granted,
        is_bootstrap_operator: opts.isBootstrapOperator ?? false,
      })
    }
    if (url.includes(`${API_ROOT}/admin/blocked-emails`)) {
      const blocked = opts.blocked ?? []
      if (method === "GET") {
        return jsonResponse({ data: blocked, count: blockedCount })
      }
      if (method === "DELETE") {
        blockedCount -= 1
        return new Response(null, { status: 204 })
      }
      return jsonResponse(
        {
          ...BLOCKED_DOMAIN,
          blocked_account_count: opts.blockedAccountCount ?? 0,
        },
        201,
      )
    }
    if (url.endsWith("/bootstrap-operator")) {
      return new Response(null, { status: 204 })
    }
    if (url.endsWith(`${API_ROOT}/auth/profile`)) {
      if (opts.profileFails) {
        return jsonResponse({ detail: "The profile could not be read" }, 500)
      }
      return jsonResponse({
        ...organizationContext().caller,
        has_password: opts.hasPassword ?? false,
        signs_in_with_a_provider: opts.signsInWithAProvider ?? false,
      })
    }
    if (url.endsWith("/password-link")) {
      return jsonResponse(opts.passwordLink, 201)
    }
    if (url.includes(`${API_ROOT}/admin/users`)) {
      if (method === "GET") {
        return jsonResponse({
          data: accounts,
          count: opts.count ?? accounts.length,
        })
      }
      const body = init?.body ? JSON.parse(String(init.body)) : {}
      return jsonResponse({ ...accounts[0], ...body })
    }
    return jsonResponse({})
  })

  return requests
}

function renderPage(
  ui: ReactElement,
  url = "/admin/accounts",
  mail: MailReadiness = "none",
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <DeploymentProvider value={bootstrap({ mail })}>
      <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    </DeploymentProvider>,
    { url },
  )
}

function rowFor(name: string) {
  return screen
    .getAllByRole("row")
    .find((row) => within(row).queryByText(name) !== null) as HTMLElement
}

const ANALYST = deploymentUser({
  id: "bbbbbbbb-0000-0000-0000-000000000000",
  full_name: "Analyst",
  email: "analyst@example.com",
})

const OPERATOR = deploymentUser({
  id: "aaaaaaaa-0000-0000-0000-000000000000",
  full_name: "Operator",
  email: null,
  is_superuser: true,
  is_bootstrap_operator: true,
  is_self: true,
  last_sign_in_at: "2026-01-01T00:00:00+00:00",
})

const BLOCKED_DOMAIN: BlockedEmail = {
  id: "cccccccc-0000-0000-0000-000000000000",
  pattern: "spam.example",
  kind: "domain",
  reason: "throwaway signups",
  created_by_user_id: null,
  created_at: "2026-01-01T00:00:00+00:00",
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

describe("DeploymentAccountsPage", () => {
  it("lists every account with its organizations, sign-in and standing", async () => {
    mockApi({ accounts: [OPERATOR, ANALYST] })
    await renderPage(<DeploymentAccountsPage />)

    expect(await screen.findByText("Analyst")).toBeInTheDocument()
    expect(screen.getByText("analyst@example.com")).toBeInTheDocument()
    const analyst = rowFor("Analyst")
    expect(
      within(analyst).getByText("Default organization (member)"),
    ).toBeInTheDocument()
    // Never signed in reads as "never" rather than a dash: the page is about
    // whether the account is still in use, and no stamp is the finding.
    expect(within(analyst).getByText("never")).toBeInTheDocument()
    expect(
      within(rowFor("Operator")).getByText("BOOTSTRAP OPERATOR"),
    ).toBeInTheDocument()
  })

  it("keeps an account's actions on its card on a phone", async () => {
    stubPhone()
    mockApi({ accounts: [OPERATOR, ANALYST] })
    await renderPage(<DeploymentAccountsPage />)

    expect(await screen.findByText("Analyst")).toBeInTheDocument()
    expect(screen.queryByRole("grid")).not.toBeInTheDocument()
    const card = screen.getByText("Analyst").closest("li") as HTMLElement
    expect(rowMenuTriggers(card).length).toBeGreaterThan(0)
  })

  it("marks a membership the organization roster would have dropped", async () => {
    mockApi({
      accounts: [
        deploymentUser({
          full_name: "Stuck",
          organizations: [
            {
              organization_id: "11111111-1111-1111-1111-111111111111",
              name: "Default organization",
              slug: "default",
              role: "member",
              status: "suspended",
            },
          ],
        }),
      ],
    })
    await renderPage(<DeploymentAccountsPage />)

    expect(
      await screen.findByText("Default organization (member, suspended)"),
    ).toBeInTheDocument()
  })

  it("deactivates an account after a confirmation", async () => {
    const requests = mockApi({ accounts: [ANALYST] })
    const user = userEvent.setup()
    await renderPage(<DeploymentAccountsPage />)
    await screen.findByText("Analyst")
    await pressRowAction(user, "Deactivate Analyst")
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Deactivate account",
      }),
    )

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.url).toContain(`${API_ROOT}/admin/users/${ANALYST.id}`)
    expect(patch?.body).toEqual({ is_active: false })
  })

  it("opens the deactivation without an earlier action's error", async () => {
    mockApi({ accounts: [ANALYST] })
    const answer = vi.mocked(fetch).getMockImplementation()
    vi.mocked(fetch).mockImplementation(async (input, init) =>
      init?.method === "PATCH"
        ? jsonResponse({ detail: "That account cannot be promoted" }, 409)
        : answer!(input, init),
    )
    const user = userEvent.setup()
    await renderPage(<DeploymentAccountsPage />)
    await screen.findByText("Analyst")
    await pressRowAction(user, /^Make operator|operator access/)
    expect(
      await screen.findByText("That account cannot be promoted"),
    ).toBeInTheDocument()

    await pressRowAction(user, "Deactivate Analyst")

    const dialog = await screen.findByRole("alertdialog")
    expect(
      within(dialog).queryByText("That account cannot be promoted"),
    ).not.toBeInTheDocument()
  })

  it("undoes a deactivation from its toast", async () => {
    const requests = mockApi({ accounts: [ANALYST] })
    const user = userEvent.setup()
    await renderPage(<DeploymentAccountsPage />)
    await screen.findByText("Analyst")
    await pressRowAction(user, "Deactivate Analyst")
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Deactivate account",
      }),
    )
    expect(await screen.findByText("Account deactivated")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(
        requests
          .filter((request) => request.method === "PATCH")
          .map((request) => request.body),
      ).toEqual([{ is_active: false }, { is_active: true }]),
    )
  })

  it("hands over a password link to share where mail did not go out", async () => {
    const requests = mockApi({
      accounts: [ANALYST],
      passwordLink: {
        mail_sent: false,
        link: "/#/reset-password?token=shared.abc",
        expires_at: "2026-10-14T12:00:00Z",
      },
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Send Analyst a password link")
    await user.click(screen.getByRole("button", { name: "Create the link" }))

    const post = requests.find((request) => request.method === "POST")
    expect(post?.url).toContain(
      `${API_ROOT}/admin/users/${ANALYST.id}/password-link`,
    )
    expect(
      await screen.findByText(/Otari did not send the email/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        `${window.location.origin}${window.location.pathname}#/reset-password?token=shared.abc`,
      ),
    ).toBeInTheDocument()
  })

  it.each([
    ["none", "Create the link"],
    ["delivers", "Email the link"],
  ] as const)(
    "offers to %s the link by what a recipient actually receives",
    async (mail, label) => {
      mockApi({ accounts: [ANALYST] })
      await renderPage(<DeploymentAccountsPage />, "/admin/accounts", mail)

      const user = userEvent.setup()
      await screen.findByText("Analyst")
      await pressRowAction(user, "Send Analyst a password link")

      expect(screen.getByRole("button", { name: label })).toBeInTheDocument()
    },
  )

  it("says the link was emailed, and shows none, where mail went out", async () => {
    mockApi({
      accounts: [ANALYST],
      passwordLink: {
        mail_sent: true,
        link: null,
        expires_at: "2026-10-14T12:00:00Z",
      },
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Send Analyst a password link")
    await user.click(screen.getByRole("button", { name: "Create the link" }))

    expect(
      await screen.findByText(/link to set a new password was sent to/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/reset-password/)).not.toBeInTheDocument()
  })

  it("offers no password link for a deactivated account, and says why", async () => {
    mockApi({
      accounts: [deploymentUser({ full_name: "Analyst", is_active: false })],
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    // A refused item is named by its label, with the reason under it and on the
    // trigger's own name.
    expect(await getRowMenuItem(user, /^Password link…/)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", {
        name: /^Row actions.*Reactivate this account first/,
      }),
    ).toBeInTheDocument()
  })

  it("reactivates a deactivated account with no confirmation", async () => {
    const requests = mockApi({
      accounts: [deploymentUser({ full_name: "Analyst", is_active: false })],
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Reactivate Analyst")

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.body).toEqual({ is_active: true })
  })

  it("grants operator access on its own, leaving the active flag alone", async () => {
    const requests = mockApi({ accounts: [ANALYST] })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Grant operator access to Analyst")

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.body).toEqual({ is_superuser: true })
  })

  it("undoes an operator removal from its toast", async () => {
    const requests = mockApi({
      accounts: [deploymentUser({ ...ANALYST, is_superuser: true }), OPERATOR],
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Remove operator access from Analyst")
    expect(
      await screen.findByText("Operator access removed"),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(
        requests
          .filter((request) => request.method === "PATCH")
          .map((request) => request.body),
      ).toEqual([{ is_superuser: false }, { is_superuser: true }]),
    )
  })

  it("disables the two lockout controls on the caller's own row, with the reason", async () => {
    // A caller who is not the bootstrap identity, which is what makes the *self*
    // reason the one on the control: a row that is both takes the bootstrap
    // reason, because the self reason's remedy ("another operator") is one no
    // operator can carry out on the bootstrap row. `accounts.test.ts` pins that
    // order; this pins the plain case.
    const SELF = deploymentUser({
      id: "cccccccc-0000-0000-0000-000000000000",
      full_name: "Reader",
      is_superuser: true,
      is_self: true,
    })
    mockApi({ accounts: [SELF, ANALYST] })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Reader")
    const own = rowFor("Reader")
    expect(await getRowMenuItem(user, /^Deactivate…/, own)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(await getRowMenuItem(user, /^Remove operator/, own)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      within(own).getByRole("button", {
        name: /^Row actions.*This is your own account/,
      }),
    ).toBeInTheDocument()
    // The other row keeps both, so the guard is about who the row is and not
    // about the page being read-only.
    expect(
      await getRowMenuItem(user, "Deactivate Analyst", rowFor("Analyst")),
    ).not.toHaveAttribute("aria-disabled", "true")
  })

  it("disables them on the caller's own row when it is also the bootstrap one", async () => {
    // The ordinary shape: one operator identity, marked, and reading
    // its own row. Both controls are still off, and the reason is the one that
    // stays true whoever is reading.
    mockApi({ accounts: [OPERATOR, ANALYST] })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Operator")
    const own = rowFor("Operator")
    expect(await getRowMenuItem(user, /^Deactivate…/, own)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(await getRowMenuItem(user, /^Remove operator/, own)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      within(own).getByRole("button", {
        name: /^Row actions.*The bootstrap operator/,
      }),
    ).toBeInTheDocument()
  })

  it("disables them on the bootstrap operator seen by another operator", async () => {
    mockApi({
      accounts: [
        deploymentUser({
          full_name: "Anchor",
          is_superuser: true,
          is_bootstrap_operator: true,
        }),
      ],
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Anchor")
    expect(await getRowMenuItem(user, /^Deactivate…/)).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", {
        name: /^Row actions.*The bootstrap operator/,
      }),
    ).toBeInTheDocument()
  })

  it("points a caller with no password at the account page", async () => {
    // Such a caller can set one there, so the master key is not their only route.
    mockApi({
      accounts: [deploymentUser({ ...ANALYST, is_superuser: true }), OPERATOR],
      isBootstrapOperator: true,
      hasPassword: false,
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Make Analyst the bootstrap operator")

    expect(
      await screen.findByText(/Set one in Account settings, or run/),
    ).toBeInTheDocument()
    expect(
      await screen.findByText(/with the master key\.$/),
    ).toBeInTheDocument()
  })

  it("offers a caller a provider signs in only the master key", async () => {
    // The password endpoint refuses such an account a password, so the account page is no route.
    mockApi({
      accounts: [deploymentUser({ ...ANALYST, is_superuser: true }), OPERATOR],
      isBootstrapOperator: true,
      hasPassword: false,
      signsInWithAProvider: true,
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Make Analyst the bootstrap operator")

    expect(
      await screen.findByText(/cannot be given a password, so instead run/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Account settings/)).toBeNull()
  })

  it("hands the bootstrap operator role on with the caller's password", async () => {
    const successor = deploymentUser({ ...ANALYST, is_superuser: true })
    const requests = mockApi({
      accounts: [successor, OPERATOR],
      isBootstrapOperator: true,
      hasPassword: true,
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Make Analyst the bootstrap operator")
    await userEvent.type(
      await screen.findByLabelText(/Your current password/),
      "hunter2-hunter2",
    )
    await userEvent.click(
      screen.getByRole("button", { name: "Make bootstrap operator" }),
    )

    await waitFor(() => {
      const posted = requests.find((request) =>
        request.url.endsWith("/bootstrap-operator"),
      )
      expect(posted?.url).toContain(
        `${API_ROOT}/admin/users/${successor.id}/bootstrap-operator`,
      )
      expect(posted?.body).toEqual({ current_password: "hunter2-hunter2" })
    })
  })

  it("tells an account with no password to set one or use the master key", async () => {
    const successor = deploymentUser({ ...ANALYST, is_superuser: true })
    const requests = mockApi({
      accounts: [successor],
      isBootstrapOperator: true,
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Make Analyst the bootstrap operator")

    expect(
      await screen.findByText(/Your account has no password/),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(/Your current password/)).toBeNull()
    expect(
      screen.getByRole("button", { name: "Make bootstrap operator" }),
    ).toBeDisabled()
    expect(
      requests.some((request) => request.url.endsWith("/bootstrap-operator")),
    ).toBe(false)
  })

  it("reports a profile that could not be read, with a way to try again", async () => {
    mockApi({
      accounts: [deploymentUser({ ...ANALYST, is_superuser: true })],
      isBootstrapOperator: true,
      profileFails: true,
    })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    await pressRowAction(user, "Make Analyst the bootstrap operator")

    expect(
      await screen.findByRole("button", { name: "Try again" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Make bootstrap operator" }),
    ).toBeDisabled()
  })

  it("shows the handover disabled on the bootstrap operator's own row", async () => {
    mockApi({ accounts: [OPERATOR], isBootstrapOperator: true })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Operator")
    expect(
      await getRowMenuItem(user, /^Make bootstrap operator/),
    ).toHaveAttribute("aria-disabled", "true")
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", {
        name: /^Row actions.*This is already the bootstrap operator/,
      }),
    ).toBeInTheDocument()
  })

  it("offers the handover only to the bootstrap operator", async () => {
    mockApi({ accounts: [deploymentUser({ ...ANALYST, is_superuser: true })] })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    expect(await findRowMenuItem(user, /the bootstrap operator$/)).toBeNull()
    expect(await findRowMenuItem(user, "Deactivate Analyst")).not.toBeNull()
  })

  it("disables the handover to an account that is not an operator, with the reason", async () => {
    mockApi({ accounts: [ANALYST], isBootstrapOperator: true })
    await renderPage(<DeploymentAccountsPage />)

    const user = userEvent.setup()
    await screen.findByText("Analyst")
    expect(
      await getRowMenuItem(user, /^Make bootstrap operator/),
    ).toHaveAttribute("aria-disabled", "true")
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", {
        name: /^Row actions.*Make this account an operator first/,
      }),
    ).toBeInTheDocument()
  })

  it("asks the server for the search term, not the page on screen", async () => {
    const requests = mockApi({ accounts: [OPERATOR, ANALYST] })
    await renderPage(<DeploymentAccountsPage />)
    await screen.findByText("Analyst")

    await userEvent.type(
      screen.getByRole("searchbox", { name: "Search accounts" }),
      "analyst@",
    )

    await waitFor(() => {
      const searched = requests.filter((request) =>
        request.url.includes("search=analyst%40"),
      )
      expect(searched).not.toHaveLength(0)
    })
    // Debounced: one request for the settled term, not one per keystroke.
    expect(
      requests.filter((request) => request.url.includes("search=")),
    ).toHaveLength(1)
  })

  it("pages through the accounts on the server", async () => {
    const requests = mockApi({ accounts: [OPERATOR, ANALYST], count: 60 })
    await renderPage(<DeploymentAccountsPage />, "/admin/accounts?page=1")
    await screen.findByText("Analyst")

    expect(
      requests.some((request) =>
        request.url.includes("/admin/users?skip=25&limit=25"),
      ),
    ).toBe(true)
  })

  it("falls back to a valid page and size when the URL carries neither", async () => {
    const requests = mockApi({ accounts: [OPERATOR, ANALYST] })
    await renderPage(
      <DeploymentAccountsPage />,
      "/admin/accounts?page=-3&size=0",
    )
    await screen.findByText("Analyst")

    const listed = requests.filter(
      (request) =>
        request.method === "GET" && request.url.includes("/admin/users?"),
    )
    expect(listed.length).toBeGreaterThan(0)
    for (const request of listed) {
      expect(request.url).toContain("skip=0&limit=25")
    }
  })

  it("says the surface is not for you when the gate refuses", async () => {
    mockApi({ granted: false })
    await renderPage(<DeploymentAccountsPage />)

    expect(
      await screen.findByText("Accounts is not available to you"),
    ).toBeInTheDocument()
    expect(screen.queryByRole("grid")).not.toBeInTheDocument()
  })

  it("reports a gate that failed rather than calling the page not yours", async () => {
    // A 500 leaves `granted` false the same way a refusal does, and the two are
    // not the same thing to tell an operator.
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      String(input).includes(`${API_ROOT}/admin/access`)
        ? jsonResponse({ detail: "Database error" }, 500)
        : jsonResponse({}),
    )
    await renderPage(<DeploymentAccountsPage />)

    expect(await screen.findByText("Database error")).toBeInTheDocument()
    expect(screen.queryByText("Accounts is not available to you")).toBeNull()
  })

  it("does not fetch the list before the gate has answered yes", async () => {
    const requests = mockApi({ granted: false })
    await renderPage(<DeploymentAccountsPage />)

    await screen.findByText("Accounts is not available to you")
    expect(
      requests.some((request) =>
        request.url.includes(`${API_ROOT}/admin/users`),
      ),
    ).toBe(false)
  })
})

describe("Blocked emails", () => {
  it("lists each entry with what it covers and why", async () => {
    mockApi({ blocked: [BLOCKED_DOMAIN] })
    await renderPage(<DeploymentAccountsPage />)

    const table = await screen.findByRole("grid", { name: "Blocked emails" })
    expect(await within(table).findByText("spam.example")).toBeInTheDocument()
    expect(within(table).getByText("DOMAIN AND SUBDOMAINS")).toBeInTheDocument()
    expect(within(table).getByText("throwaway signups")).toBeInTheDocument()
  })

  it("pages the list rather than stopping at the first page", async () => {
    const user = userEvent.setup()
    const requests = mockApi({ blocked: [BLOCKED_DOMAIN], blockedCount: 30 })
    await renderPage(<DeploymentAccountsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Next page, entries" }),
    )

    await waitFor(() =>
      expect(
        requests.some((request) =>
          request.url.includes("/admin/blocked-emails?skip=25&limit=25"),
        ),
      ).toBe(true),
    )
  })

  it("returns to the last page with rows once an unblock empties its page", async () => {
    const user = userEvent.setup()
    const requests = mockApi({ blocked: [BLOCKED_DOMAIN], blockedCount: 26 })
    await renderPage(<DeploymentAccountsPage />)

    await user.click(
      await screen.findByRole("button", { name: "Next page, entries" }),
    )
    await waitFor(() =>
      expect(
        requests.some((request) =>
          request.url.includes("/admin/blocked-emails?skip=25&limit=25"),
        ),
      ).toBe(true),
    )
    await pressRowAction(user, "Unblock spam.example…")
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Unblock",
      }),
    )

    await waitFor(() =>
      expect(
        screen.getByRole("textbox", { name: "Page number, entries" }),
      ).toHaveValue("1"),
    )
  })

  it("undoes a block from its toast", async () => {
    const user = userEvent.setup()
    const requests = mockApi({ blockedAccountCount: 1 })
    await renderPage(<DeploymentAccountsPage />)

    await user.type(
      await screen.findByRole("textbox", { name: "Address or domain" }),
      "spam.example",
    )
    await user.click(screen.getByRole("button", { name: "Block" }))
    await user.click(await screen.findByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(
        requests.some(
          (request) =>
            request.method === "DELETE" &&
            request.url.endsWith(`/admin/blocked-emails/${BLOCKED_DOMAIN.id}`),
        ),
      ).toBe(true),
    )
  })

  it("blocks what was typed and says how many accounts it caught", async () => {
    const user = userEvent.setup()
    const requests = mockApi({ blockedAccountCount: 2 })
    await renderPage(<DeploymentAccountsPage />)

    await user.type(
      await screen.findByRole("textbox", { name: "Address or domain" }),
      " @spam.example ",
    )
    await user.type(
      screen.getByRole("textbox", { name: "Reason (optional)" }),
      "throwaway signups",
    )
    await user.click(screen.getByRole("button", { name: "Block" }))

    expect(
      await screen.findByText("2 existing accounts signed out"),
    ).toBeInTheDocument()
    expect(screen.getByText("Blocked spam.example")).toBeInTheDocument()
    const posted = requests.find(
      (request) =>
        request.method === "POST" &&
        request.url.endsWith("/admin/blocked-emails"),
    )
    expect(posted?.body).toEqual({
      value: "@spam.example",
      reason: "throwaway signups",
    })
  })

  it("unblocks an entry after asking", async () => {
    const user = userEvent.setup()
    const requests = mockApi({ blocked: [BLOCKED_DOMAIN] })
    await renderPage(<DeploymentAccountsPage />)

    await pressRowAction(user, "Unblock spam.example…")
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Unblock",
      }),
    )

    await waitFor(() =>
      expect(
        requests.some(
          (request) =>
            request.method === "DELETE" &&
            request.url.endsWith(`/admin/blocked-emails/${BLOCKED_DOMAIN.id}`),
        ),
      ).toBe(true),
    )
  })
})
