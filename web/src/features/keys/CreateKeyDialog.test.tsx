import { act, fireEvent, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { type RefObject, useEffect, useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { Budget, WorkspaceBudgetDefault } from "@/client"
import { CreateKeyDialog } from "@/features/keys/CreateKeyDialog"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  apiKey,
  bootstrap,
  budget,
  organizationContext,
  organizationMember,
  workspace,
  workspaceBudgetDefault,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"
import { pickOption, selectTrigger } from "@/tests/select"

const SECRET = "gw-NEWSECRET0000000000000000000000000000000000000000000000"

/** The local calendar date `days` from now, as a date input holds it. */
function localDate(days: number): string {
  const at = new Date(Date.now() + days * 86_400_000)
  const pad = (value: number) => String(value).padStart(2, "0")
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())}`
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

type Role = "owner" | "admin" | "member"

const WORKSPACE_ID = "ws-data"

/**
 * The gateway as a caller of `role` sees it. `isOperator` is the deployment's
 * operator, who reads the deployment's budgets; anyone else reads the
 * organization's, and only if they own or administer it. One workspace, whose
 * per-person defaults are `defaults`.
 */
function mockApi({
  role,
  isOperator,
  budgets = [],
  defaults = [],
  lifetimeDays = null,
}: {
  role: Role
  isOperator: boolean
  budgets?: Budget[]
  defaults?: WorkspaceBudgetDefault[]
  /** The deployment's `max_api_key_lifetime_days`, null for no limit. */
  lifetimeDays?: number | null
}) {
  const writes: { url: string; body: Record<string, unknown> }[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    if (url === `${API_ROOT}/organizations/me`) {
      return json(
        organizationContext({
          role,
          deployment_operator: isOperator,
          max_api_key_lifetime_days: lifetimeDays,
        }),
      )
    }
    if (method === "POST") {
      const body = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >
      writes.push({ url, body })
      if (/\/keys$/.test(url)) {
        return json({
          ...apiKey({
            id: "key-new",
            key_name: String(body.key_name),
            key_prefix: SECRET.slice(0, 10),
            key_suffix: SECRET.slice(-4),
            expires_at: (body.expires_at as string | null) ?? null,
          }),
          key: SECRET,
        })
      }
      return json({ id: "ceiling-1", ...body }, 201)
    }
    if (url.includes("/organizations/me/budgets")) {
      return json({ data: isOperator ? [] : budgets, count: budgets.length })
    }
    if (url.includes(`${API_ROOT}/budgets`))
      return json(isOperator ? budgets : [])
    if (url.includes(`/workspaces/${WORKSPACE_ID}/member-budget-policies`)) {
      return json({ data: defaults, count: defaults.length })
    }
    if (url.startsWith(`${API_ROOT}/workspaces?`)) {
      return json({
        data: [workspace({ id: WORKSPACE_ID, name: "Data" })],
        count: 1,
      })
    }
    // The caller's own row, which is what gives them an owner id to bill through.
    if (url.includes("/members")) {
      return json({
        data: [organizationMember({ attribution_user_id: "owner-1" })],
        count: 1,
      })
    }
    return json([])
  })
  return writes
}

async function openDialog(returnFocusRef?: RefObject<HTMLElement | null>) {
  const user = userEvent.setup()
  await renderWithRouter(<div />, {
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <SelectedWorkspaceProvider>
            <CreateKeyDialog
              isOpen
              onOpenChange={() => undefined}
              returnFocusRef={returnFocusRef}
            />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
  const dialog = await screen.findByRole("dialog")
  return { user, dialog }
}

/**
 * The dialog as the shell holds it: open and closed by a plain setter, the way
 * the shell closes it when Back leaves the page it was opened on.
 */
async function openHeldDialog() {
  const shell: { setOpen: (open: boolean) => void } = {
    setOpen: () => undefined,
  }
  function Held() {
    const [isOpen, setOpen] = useState(true)
    useEffect(() => {
      shell.setOpen = setOpen
    }, [])
    return <CreateKeyDialog isOpen={isOpen} onOpenChange={setOpen} />
  }
  const user = userEvent.setup()
  await renderWithRouter(<div />, {
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <SelectedWorkspaceProvider>
            <Held />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
  const dialog = await screen.findByRole("dialog")
  const reopen = async () => {
    act(() => shell.setOpen(false))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    act(() => shell.setOpen(true))
    return screen.findByRole("dialog")
  }
  return { user, dialog, reopen }
}

async function createKey(
  user: ReturnType<typeof userEvent.setup>,
  dialog: HTMLElement,
) {
  const submit = within(dialog).getByRole("button", { name: "Create API key" })
  await waitFor(() => expect(submit).toBeEnabled())
  await user.click(submit)
}

describe("CreateKeyDialog", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("hands over the secret alone, with no example requests", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await user.type(within(dialog).getByLabelText("Name"), "ci-bot")
    await createKey(user, dialog)

    const created = await screen.findByRole("dialog", {
      name: "API key created",
    })
    expect(within(created).getByLabelText("Secret key")).toBeInTheDocument()
    expect(within(created).queryByText("Send your first request")).toBeNull()
    expect(within(created).queryByLabelText("curl")).toBeNull()
    expect(
      within(created).getByRole("button", { name: "Create another" }),
    ).toBeVisible()
  })

  it("asks for an expiry within the deployment's key lifetime limit", async () => {
    const writes = mockApi({
      role: "owner",
      isOperator: false,
      lifetimeDays: 30,
    })
    const { user, dialog } = await openDialog()
    const submit = within(dialog).getByRole("button", {
      name: "Create API key",
    })

    expect(
      await within(dialog).findByText(
        /^Required, and no later than .*: this deployment lets a key live at most 30 days\.$/,
      ),
    ).toBeVisible()
    expect(submit).toBeDisabled()

    fireEvent.change(within(dialog).getByLabelText("Expires"), {
      target: { value: localDate(31) },
    })
    expect(
      within(dialog).getByText(/^Pick a time no later than /),
    ).toBeVisible()
    expect(submit).toBeDisabled()

    fireEvent.change(within(dialog).getByLabelText("Expires"), {
      target: { value: localDate(29) },
    })
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    const sent = writes.find(({ url }) => /\/keys$/.test(url))?.body
    expect(sent?.expires_at).toBe(
      new Date(`${localDate(29)}T00:00`).toISOString(),
    )
  })

  it("leaves the expiry optional where the deployment sets no limit", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { dialog } = await openDialog()

    expect(
      await within(dialog).findByText(
        "Optional. The key stops working at this time.",
      ),
    ).toBeVisible()
    await waitFor(() =>
      expect(
        within(dialog).getByRole("button", { name: "Create API key" }),
      ).toBeEnabled(),
    )
  })

  it("offers an existing budget to the operator under More options and caps the new key by it", async () => {
    const writes = mockApi({
      role: "owner",
      isOperator: true,
      budgets: [budget({ budget_id: "b-team", name: "Team standard" })],
    })
    const { user, dialog } = await openDialog()
    await user.type(within(dialog).getByLabelText("Name"), "ci-bot")
    await user.click(
      within(dialog).getByRole("button", { name: "More options" }),
    )
    await pickOption(user, "Budget", /^Team standard/, dialog)
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    await waitFor(() =>
      expect(writes.map((write) => write.url)).toContain(
        `${API_ROOT}/scoped-budgets`,
      ),
    )
    const ceiling = writes.find(
      (write) => write.url === `${API_ROOT}/scoped-budgets`,
    )
    expect(ceiling?.body).toMatchObject({
      scope_type: "api_token",
      scope_id: "key-new",
      budget_id: "b-team",
    })
    // No budget of its own is made when an existing one is picked.
    expect(writes.some((write) => write.url.endsWith("/budgets"))).toBe(false)
  })

  it("keeps focus on the secret when the form gives way to it", async () => {
    mockApi({ role: "owner", isOperator: false })
    const elsewhere = document.createElement("button")
    document.body.append(elsewhere)
    const { user, dialog } = await openDialog({ current: elsewhere })
    await user.type(within(dialog).getByLabelText("Name"), "ci-bot")
    await createKey(user, dialog)

    const created = await screen.findByRole("dialog", {
      name: "API key created",
    })
    await new Promise((resolve) => requestAnimationFrame(resolve))
    expect(within(created).getByLabelText("Secret key")).toHaveFocus()
    elsewhere.remove()
  })

  it("opens empty after the shell closed it over a draft", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { user, dialog, reopen } = await openHeldDialog()
    await user.type(within(dialog).getByLabelText("Name"), "ci-bot")

    const reopened = await reopen()
    expect(within(reopened).getByLabelText("Name")).toHaveValue("")
  })

  it("never reopens on the last key's secret after the shell closed it", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { user, dialog, reopen } = await openHeldDialog()
    await user.type(within(dialog).getByLabelText("Name"), "ci-bot")
    await createKey(user, dialog)
    await screen.findByRole("dialog", { name: "API key created" })

    const reopened = await reopen()
    expect(reopened).toHaveAccessibleName("Create API key")
    expect(within(reopened).queryByLabelText("Secret key")).toBeNull()
  })

  it("offers an organization owner the organization's budgets", async () => {
    mockApi({
      role: "admin",
      isOperator: false,
      budgets: [budget({ budget_id: "b-org", name: "Org standard" })],
    })
    const { user, dialog } = await openDialog()
    await user.click(
      within(dialog).getByRole("button", { name: "More options" }),
    )
    expect(await within(dialog).findByText("Budget")).toBeVisible()
  })

  it("does not offer a budget that backs a workspace's per-person default", async () => {
    mockApi({
      role: "admin",
      isOperator: false,
      budgets: [
        budget({ budget_id: "b-default", name: "Each Data member, weekly" }),
        budget({ budget_id: "b-team", name: "Team standard" }),
      ],
      defaults: [
        workspaceBudgetDefault({
          workspace_id: WORKSPACE_ID,
          budget_id: "b-default",
        }),
      ],
    })
    const { user, dialog } = await openDialog()
    await user.click(
      within(dialog).getByRole("button", { name: "More options" }),
    )
    await waitFor(() => expect(selectTrigger("Budget", dialog)).toBeEnabled())
    await user.click(selectTrigger("Budget", dialog))

    expect(
      await screen.findByRole("option", { name: /^Team standard/ }),
    ).toBeVisible()
    expect(
      screen.queryByRole("option", { name: /^Each Data member/ }),
    ).not.toBeInTheDocument()
  })

  it("refuses a limit that is not a positive amount, and says why on the field", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    const limit = await within(dialog).findByLabelText(
      "Spend limit, in dollars",
    )
    await user.type(limit, "abc")

    const message = "Enter a number above zero, like 12.50, or leave it empty."
    expect(within(dialog).getByRole("alert")).toHaveTextContent(message)
    expect(limit).toHaveAttribute("aria-invalid", "true")
    expect(limit).toHaveAccessibleDescription(message)
    expect(
      within(dialog).getByRole("button", { name: "Create API key" }),
    ).toBeDisabled()

    await user.clear(limit)
    await user.type(limit, "12.50")
    expect(within(dialog).queryByText(message)).toBeNull()
    expect(limit).not.toHaveAttribute("aria-invalid")
  })

  it("offers a member no budget and says who sets one", async () => {
    mockApi({
      role: "member",
      isOperator: false,
      budgets: [budget({ budget_id: "b-org", name: "Org standard" })],
    })
    const { dialog } = await openDialog()
    expect(await within(dialog).findByText("Spend limit")).toBeVisible()
    expect(within(dialog).getByText(/Set by owners and admins/)).toBeVisible()
    expect(
      within(dialog).queryByRole("button", { name: /Budget/ }),
    ).not.toBeInTheDocument()
    expect(
      within(dialog).queryByLabelText("Spend limit, in dollars"),
    ).not.toBeInTheDocument()
  })
})

describe("what a new key carries", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  /** The one key the dialog posted, and where it posted it. */
  function posted(writes: ReturnType<typeof mockApi>) {
    const post = writes.find((write) => /\/keys$/.test(write.url))
    if (!post) throw new Error("no key was posted")
    return post
  }

  async function moreOptions(
    user: ReturnType<typeof userEvent.setup>,
    dialog: HTMLElement,
  ) {
    await user.click(
      within(dialog).getByRole("button", { name: "More options" }),
    )
  }

  it.each([
    { read: "/users", state: "is still out" },
    // The roster is half of what says which users the picker may offer.
    { read: "/members", state: "failed" },
  ])(
    "does not call a named owner new while the $read read $state",
    async ({ read, state }) => {
      mockApi({ role: "owner", isOperator: true })
      const answer = vi.mocked(fetch).getMockImplementation()
      vi.mocked(fetch).mockImplementation(async (input, init) => {
        const url = String(input)
        if (!url.includes(read)) return answer!(input, init)
        return state === "failed"
          ? json({ detail: "no" }, 500)
          : new Promise<Response>(() => {})
      })
      const { user, dialog } = await openDialog()
      await moreOptions(user, dialog)
      await user.type(
        within(dialog).getByPlaceholderText(/Pick a user/),
        "alice",
      )
      await user.click(within(dialog).getByLabelText("Name"))

      expect(
        within(dialog).queryByText(/starts unrestricted/),
      ).not.toBeInTheDocument()
    },
  )

  it("sends the owner the operator names, and the access narrowed under More options", async () => {
    const writes = mockApi({ role: "owner", isOperator: true })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.type(within(dialog).getByPlaceholderText(/Pick a user/), "alice")
    // Off the picker first: its open list hides the rest of the dialog.
    await user.click(within(dialog).getByLabelText("Name"))
    await user.click(within(dialog).getByRole("button", { name: "Block all" }))
    await user.click(within(dialog).getByRole("button", { name: "No tool" }))
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body).toMatchObject({
      user_id: "alice",
      allowed_models: [],
      allowed_tools: [],
    })
  })

  it("sends the default scopes and the deployment's user setting when left alone", async () => {
    const writes = mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body).toMatchObject({
      scopes: [
        "inference:run",
        "web:search",
        "web:fetch",
        "code:execute",
        "mcp:read",
        "mcp:execute",
      ],
      reject_user_mismatch: null,
      allowed_models: null,
      allowed_tools: null,
    })
  })

  it("sends the scopes checked", async () => {
    const writes = mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.click(
      within(dialog).getByRole("button", { name: /Advanced scopes/ }),
    )
    await user.click(
      within(dialog).getByRole("checkbox", {
        name: "All coding agents scopes",
      }),
    )
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body.scopes).toEqual([
      "inference:run",
      "web:search",
      "web:fetch",
      "code:execute",
      "mcp:read",
      "mcp:execute",
      "telemetry:write",
      "agents:write",
    ])
  })

  it("lets the operator grant the metrics scope and sends it", async () => {
    const writes = mockApi({ role: "owner", isOperator: true })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.click(
      within(dialog).getByRole("button", { name: /Advanced scopes/ }),
    )
    await user.click(
      within(dialog).getByRole("checkbox", {
        name: /Scrape Prometheus metrics/,
      }),
    )
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body.scopes).toContain("metrics:read")
  })

  it("offers a member no metrics scope", async () => {
    mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.click(
      within(dialog).getByRole("button", { name: /Advanced scopes/ }),
    )
    expect(
      within(dialog).getByRole("checkbox", { name: /Read its own budget/ }),
    ).toBeVisible()
    expect(
      within(dialog).queryByRole("checkbox", {
        name: /Scrape Prometheus metrics/,
      }),
    ).toBeNull()
  })

  it("pins a key to accept a mismatched user field", async () => {
    const writes = mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await pickOption(
      user,
      "When a request names a different user",
      "Always accept",
      dialog,
    )
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body.reject_user_mismatch).toBe(false)
  })

  it("makes the operator a service key, exempt from budget", async () => {
    const writes = mockApi({ role: "owner", isOperator: true })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.click(within(dialog).getByLabelText("Service key"))
    await user.click(within(dialog).getByLabelText("Exempt from budget"))
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    expect(posted(writes).body).toMatchObject({
      is_service_key: true,
      end_user_budget_ids: [],
      end_user_budget_id: null,
      max_end_users: null,
      exclude_from_budget: true,
    })
  })

  it("makes an organization owner the organization's service key", async () => {
    const writes = mockApi({ role: "owner", isOperator: false })
    const { user, dialog } = await openDialog()
    await moreOptions(user, dialog)
    await user.click(within(dialog).getByLabelText("Service key"))
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    const post = posted(writes)
    expect(post.url).toBe(`${API_ROOT}/organizations/me/keys`)
    expect(post.body).toMatchObject({
      is_service_key: true,
      end_user_budget_ids: [],
      end_user_budget_id: null,
      max_end_users: 10000,
    })
  })

  it("offers a member no service key, and sends neither an owner nor an exemption", async () => {
    const writes = mockApi({ role: "member", isOperator: false })
    const { user, dialog } = await openDialog()
    expect(within(dialog).queryByPlaceholderText(/Pick a user/)).toBeNull()
    await moreOptions(user, dialog)
    expect(within(dialog).queryByLabelText("Service key")).toBeNull()
    expect(within(dialog).queryByLabelText("Exempt from budget")).toBeNull()
    await createKey(user, dialog)

    await screen.findByRole("dialog", { name: "API key created" })
    const post = posted(writes)
    expect(post.url).toBe(`${API_ROOT}/organizations/me/keys`)
    expect(post.body).not.toHaveProperty("user_id")
    expect(post.body).not.toHaveProperty("exclude_from_budget")
  })
})
