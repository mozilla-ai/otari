import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  McpCatalogServer,
  McpCatalogSyncStatus,
  McpServerFoldCandidate,
  WorkspaceMcpServer,
  WorkspaceMcpServerHealth,
} from "@/client"
import { McpCatalogDialog } from "@/features/tools/McpCatalogDialog"
import {
  mcpCatalogServer,
  mcpCatalogSyncStatus,
  mcpServerFoldCandidate,
  workspaceMcpServer,
  workspaceMcpServerHealth,
} from "@/tests/fixtures"

const WORKSPACE = "11111111-1111-1111-1111-111111111111"

const SENTRY = mcpCatalogServer({
  icon_url: "https://mcp.sentry.example/icon.png",
  logo_url: "/api/v1/mcp-catalog/logos/io.example/sentry?v=abc",
})
const STRIPE = mcpCatalogServer({
  id: "99999999-9999-9999-9999-999999999999",
  name: "com.stripe/mcp",
  title: "Stripe",
  description: "Payments.",
  url: "https://mcp.stripe.example/",
  requires_token: true,
})
const LINEAR = mcpCatalogServer({
  id: "77777777-7777-7777-7777-777777777777",
  name: "app.linear/linear",
  title: "Linear",
  description: "Issues and projects.",
  url: "https://mcp.linear.example/mcp",
})

const LOOKUP = "/api/v1/organizations/me/mcp-servers/same-url"

const LOADED = mcpCatalogSyncStatus({
  outcome: "complete",
  server_count: 3,
  is_stale: false,
  last_completed_at: "2026-11-12T08:00:00+00:00",
  finished_at: "2026-11-12T08:00:00+00:00",
})

interface Call {
  url: string
  method: string
  body: Record<string, unknown> | undefined
}

/**
 * Answers the catalog's reads, a sync request, the sign-in probe and the
 * create. `probes` maps a URL to what a check with no credential found;
 * `created` maps a server name to what its create answers: a stored server, or
 * a refusal's detail.
 */
function mockApi({
  status = LOADED,
  afterRequest = { ...LOADED, requested: true },
  popular = [LINEAR, SENTRY],
  servers = [SENTRY, STRIPE, LINEAR],
  probes = {},
  created = {},
  inWorkspace = [],
  copies = {},
}: {
  status?: McpCatalogSyncStatus
  afterRequest?: McpCatalogSyncStatus
  popular?: McpCatalogServer[]
  servers?: McpCatalogServer[]
  probes?: Record<string, WorkspaceMcpServerHealth>
  created?: Record<string, WorkspaceMcpServer | string>
  /** Catalog names the workspace already has, which the gateway leaves out as it does. */
  inWorkspace?: string[]
  /** The workspaces' own copies of a server, by its URL, as the fold step reads them. */
  copies?: Record<string, McpServerFoldCandidate[]>
} = {}): Call[] {
  const calls: Call[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    const body =
      typeof init?.body === "string"
        ? (JSON.parse(init.body) as Record<string, unknown>)
        : undefined
    calls.push({ url, method, body })
    if (url.endsWith("/mcp-catalog/sync")) {
      return Response.json(method === "POST" ? afterRequest : status, {
        status: method === "POST" ? 202 : 200,
      })
    }
    const params = new URL(url, "http://localhost").searchParams
    const leftOut = new Set([...inWorkspace, ...params.getAll("exclude")])
    const listed = (server: McpCatalogServer) => !leftOut.has(server.name)
    if (url.includes("/mcp-catalog/popular")) {
      const shelf = popular.filter(listed)
      return Response.json({ data: shelf, count: shelf.length })
    }
    if (url.includes("/mcp-catalog/servers")) {
      const query = (params.get("q") ?? "").toLowerCase()
      const matching = servers.filter(
        (server) =>
          listed(server) && server.title.toLowerCase().includes(query),
      )
      const skip = Number(params.get("skip") ?? 0)
      const limit = Number(params.get("limit") ?? 25)
      return Response.json({
        data: matching.slice(skip, skip + limit),
        count: matching.length,
      })
    }
    if (method === "POST" && url === LOOKUP) {
      return Response.json({ data: copies[String(body?.url)] ?? [] })
    }
    if (url.endsWith("/mcp-servers/check")) {
      return Response.json(
        probes[String(body?.url)] ?? workspaceMcpServerHealth(),
      )
    }
    if (url.endsWith("/mcp-servers") && method === "POST") {
      const answer = created[String(body?.name)]
      if (typeof answer === "string") {
        return Response.json({ detail: answer }, { status: 409 })
      }
      return Response.json(
        answer ?? workspaceMcpServer({ name: String(body?.name) }),
        { status: 201 },
      )
    }
    return Response.json({})
  })
  return calls
}

function renderDialog(
  existing: WorkspaceMcpServer[] = [],
  onAddByUrl?: () => void,
  signInUnavailable?: string,
  canAddForOrganization?: boolean,
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <McpCatalogDialog
        isOpen
        onOpenChange={() => {}}
        workspaceId={WORKSPACE}
        workspaceName="Alpha"
        existing={existing}
        onAddByUrl={onAddByUrl}
        signInUnavailable={signInUnavailable}
        canAddForOrganization={canAddForOrganization}
      />
    </QueryClientProvider>,
  )
}

function creates(calls: Call[]): Call[] {
  return calls.filter(
    (call) => call.method === "POST" && call.url.endsWith("/mcp-servers"),
  )
}

describe("McpCatalogDialog", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("opens on the Popular servers, not on the whole catalog", async () => {
    const calls = mockApi()
    renderDialog()

    const popular = await screen.findByRole("list", { name: "Popular" })
    expect(within(popular).getByText("Linear")).toBeInTheDocument()
    expect(within(popular).getByText("Sentry")).toBeInTheDocument()
    expect(
      screen.getByText("Search to find any of the 3 servers in the catalog."),
    ).toBeInTheDocument()
    // Nothing reads the catalog's alphabetical first page before a search.
    expect(
      calls.some((call) => call.url.includes("/mcp-catalog/servers")),
    ).toBe(false)
    expect(
      screen.getByText("Listing a server here does not vouch for it."),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Add" })).toBeDisabled()
  })

  it("leaves out a server the workspace already has, on Popular and in a search", async () => {
    const calls = mockApi({ inWorkspace: [LINEAR.name] })
    const user = userEvent.setup()
    renderDialog([
      workspaceMcpServer({ url: "https://mcp.linear.example/mcp/" }),
    ])

    const popular = await screen.findByRole("list", { name: "Popular" })
    expect(within(popular).getByText("Sentry")).toBeInTheDocument()
    expect(screen.queryByText("Linear")).toBeNull()
    // The gateway is told the workspace, so its pages and counts leave them out too.
    expect(
      calls.some((call) =>
        call.url.endsWith(`/mcp-catalog/popular?workspace_id=${WORKSPACE}`),
      ),
    ).toBe(true)

    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "e",
    )
    const results = await screen.findByRole("list", { name: "Results" })
    expect(within(results).getByText("Stripe")).toBeInTheDocument()
    expect(screen.queryByText("Linear")).toBeNull()
    expect(
      calls.some(
        (call) =>
          call.url.includes("/mcp-catalog/servers") &&
          call.url.includes(`workspace_id=${WORKSPACE}`),
      ),
    ).toBe(true)
  })

  it("marks a maker's own server Official and says where it runs", async () => {
    mockApi({
      popular: [
        LINEAR,
        mcpCatalogServer({ title: "Sentry", publisher_kind: "community" }),
      ],
    })
    renderDialog()

    const popular = await screen.findByRole("list", { name: "Popular" })
    const [linear, sentry] = within(popular).getAllByRole("listitem")
    expect(within(linear).getByText("Official")).toBeInTheDocument()
    expect(
      within(linear).getByText(
        ". Runs on mcp.linear.example, its publisher's own domain",
      ),
    ).toBeInTheDocument()
    expect(within(sentry).queryByText("Official")).toBeNull()
  })

  it("keeps a pick in view under Selected once the search is cleared, listed once", async () => {
    mockApi()
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })
    const search = screen.getByRole("searchbox", { name: "Search the catalog" })

    await user.type(search, "stri")
    const results = await screen.findByRole("list", { name: "Results" })
    await user.click(
      within(results).getByRole("checkbox", { name: "Select Stripe" }),
    )
    await user.clear(search)

    const selected = await screen.findByRole("list", { name: "Selected" })
    expect(within(selected).getByText("Stripe")).toBeInTheDocument()
    expect(screen.getByText("1 selected")).toBeInTheDocument()
    await screen.findByRole("list", { name: "Popular" })

    // A Popular pick moves up too, so it is never listed twice.
    await user.click(screen.getByRole("checkbox", { name: "Select Linear" }))
    await waitFor(() => expect(screen.getAllByText("Linear")).toHaveLength(1))
    expect(
      within(screen.getByRole("list", { name: "Selected" })).getByText(
        "Linear",
      ),
    ).toBeInTheDocument()

    // Unticking it under Selected puts it back.
    await user.click(screen.getByRole("checkbox", { name: "Select Stripe" }))
    await user.click(screen.getByRole("checkbox", { name: "Select Linear" }))
    expect(screen.queryByRole("list", { name: "Selected" })).toBeNull()
    const popular = await screen.findByRole("list", { name: "Popular" })
    expect(await within(popular).findByText("Linear")).toBeInTheDocument()
  })

  it("steps back to the last page that still has results when a pick empties it", async () => {
    // Picks are left out of the pages and the count, so the only row on the
    // last page can be the one the reader just ticked.
    mockApi({
      servers: [
        ...Array.from({ length: 25 }, (_, index) =>
          mcpCatalogServer({
            name: `io.example/server-${index}`,
            title: `Server ${index}`,
          }),
        ),
        mcpCatalogServer({ name: "io.example/last", title: "Last server" }),
      ],
    })
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })
    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "server",
    )
    const results = await screen.findByRole("list", { name: "Results" })
    expect(within(results).queryByText("Last server")).toBeNull()
    await user.click(screen.getByRole("button", { name: /Next page/ }))
    const second = await screen.findByRole("list", { name: "Results" })
    expect(within(second).getByText("Last server")).toBeInTheDocument()

    await user.click(
      within(second).getByRole("checkbox", { name: "Select Last server" }),
    )
    const first = await screen.findByRole("list", { name: "Results" })
    expect(within(first).getAllByRole("listitem")).toHaveLength(25)
    expect(
      screen.queryByText(/The catalog changed since it was opened/),
    ).toBeNull()
  })

  it("states no range while the page it steps back to is still loading", async () => {
    mockApi({
      servers: Array.from({ length: 51 }, (_, index) =>
        mcpCatalogServer({
          name: `io.example/server-${index}`,
          title: `Server ${index}`,
        }),
      ),
    })
    const answer = vi.mocked(globalThis.fetch).getMockImplementation()!
    vi.mocked(globalThis.fetch).mockImplementation((input, init) => {
      const url = String(input)
      return url.includes("skip=25&") && url.includes("exclude=")
        ? new Promise<Response>(() => {})
        : answer(input, init)
    })
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })
    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "server",
    )
    const next = { name: "Next page, catalog servers" }
    expect(await screen.findByText("1–25 of 51")).toBeInTheDocument()
    await user.click(screen.getByRole("button", next))
    expect(await screen.findByText("26–50 of 51")).toBeInTheDocument()
    await user.click(screen.getByRole("button", next))
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Server 50" }),
    )

    await waitFor(() =>
      expect(
        screen.getByRole("textbox", { name: "Page number, catalog servers" }),
      ).toHaveValue("2"),
    )
    expect(screen.queryByText(/\d+–\d+ of \d+/)).toBeNull()
    expect(
      screen.getByRole("button", { name: "Previous page, catalog servers" }),
    ).toBeEnabled()
  })

  it("offers the add-by-URL form for a server the catalog does not list", async () => {
    mockApi()
    const user = userEvent.setup()
    const onAddByUrl = vi.fn()
    renderDialog([], onAddByUrl)
    await screen.findByRole("list", { name: "Popular" })
    expect(screen.getByText("Not listed?")).toBeInTheDocument()

    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "granola",
    )
    expect(
      await screen.findByText('No server matches "granola".'),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Add it by URL" }))

    expect(onAddByUrl).toHaveBeenCalledOnce()
  })

  it("offers to load an empty catalog, for this workspace", async () => {
    const calls = mockApi({
      status: mcpCatalogSyncStatus(),
      afterRequest: mcpCatalogSyncStatus({ requested: true }),
      popular: [],
    })
    const user = userEvent.setup()
    renderDialog()

    expect(
      await screen.findByText(/The catalog has not been loaded yet/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("list", { name: "Popular" })).toBeNull()
    await user.click(screen.getByRole("button", { name: "Load catalog" }))

    expect(
      await screen.findByText(/Loading the catalog. This takes a couple/),
    ).toBeInTheDocument()
    const asked = calls.find(
      (call) =>
        call.method === "POST" && call.url.endsWith("/mcp-catalog/sync"),
    )
    expect(asked?.body).toEqual({ workspace_id: WORKSPACE })
  })

  it("says why the last load failed", async () => {
    mockApi({
      status: mcpCatalogSyncStatus({
        outcome: "failed",
        error: "the registry answered HTTP 503",
      }),
      popular: [],
    })
    renderDialog()

    expect(
      await screen.findByText(
        "The last attempt failed: the registry answered HTTP 503.",
      ),
    ).toBeInTheDocument()
  })

  it("says plainly when the catalog is turned off", async () => {
    mockApi({ status: mcpCatalogSyncStatus({ mode: "off" }), popular: [] })
    renderDialog()

    expect(
      await screen.findByText(/The catalog is turned off on this deployment/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Load catalog" })).toBeNull()
  })

  it("offers a refresh once the catalog is stale, and says when one is held back", async () => {
    mockApi({
      status: {
        ...LOADED,
        is_stale: true,
        outcome: "partial",
        next_request_at: "2026-11-12T09:05:00+00:00",
      },
    })
    renderDialog()

    const refresh = await screen.findByRole("button", { name: "Refresh" })
    expect(refresh).toBeDisabled()
    expect(screen.getByText(/It can be loaded again after/)).toBeInTheDocument()
    // The catalog it holds stays browsable meanwhile.
    expect(
      await screen.findByRole("list", { name: "Popular" }),
    ).toBeInTheDocument()
  })

  it("says nothing about loading while the catalog is fresh", async () => {
    mockApi()
    renderDialog()

    await screen.findByRole("list", { name: "Popular" })
    expect(screen.queryByRole("button", { name: "Refresh" })).toBeNull()
  })

  it("asks the gateway to search, and hides Popular while it does", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })

    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "stri",
    )

    const results = await screen.findByRole("list", { name: "Results" })
    expect(within(results).getByText("Stripe")).toBeInTheDocument()
    expect(within(results).queryByText("Sentry")).toBeNull()
    expect(screen.queryByRole("list", { name: "Popular" })).toBeNull()
    expect(calls.some((call) => call.url.includes("q=stri"))).toBe(true)
  })

  it("adds each pick through the create, in the mode chosen for it, and reports what came of each", async () => {
    const calls = mockApi({
      probes: {
        // Refuses a caller with no account, so it starts on Personal.
        [LINEAR.url]: workspaceMcpServerHealth({
          status: "failing",
          error: "unauthorized",
          http_status: 401,
        }),
      },
      created: {
        Linear: workspaceMcpServer({
          name: "Linear",
          credential_mode: "per_user",
          health: null,
        }),
        Stripe: workspaceMcpServer({
          name: "Stripe",
          health: workspaceMcpServerHealth({
            tools: ["a", "b"],
            tool_count: 2,
          }),
        }),
        "Sentry 2": "This workspace already holds 50 MCP servers",
      },
    })
    const user = userEvent.setup()
    // The workspace already has a server called Sentry, at another address.
    renderDialog([workspaceMcpServer({ name: "Sentry" })])

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Linear" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Sentry" }))
    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "stri",
    )
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Stripe" }),
    )
    expect(screen.getByText("3 selected")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Add 3 servers" }))
    expect(
      screen.getByRole("heading", { name: "Add 3 servers to Alpha" }),
    ).toBeInTheDocument()

    // A title already in use is numbered, so the add is not refused for it.
    const names = screen.getAllByRole("textbox", { name: /^Name/ })
    expect(names.map((field) => (field as HTMLInputElement).value)).toEqual([
      "Linear",
      "Sentry 2",
      "Stripe",
    ])
    const linear = screen.getByRole("region", { name: "Linear" })
    await waitFor(() =>
      expect(
        within(linear).getByRole("radio", { name: "Personal accounts" }),
      ).toBeChecked(),
    )
    // A Personal server takes no shared token.
    expect(
      within(linear).queryByLabelText(/Authorization token/),
    ).not.toBeInTheDocument()
    const stripe = screen.getByRole("region", { name: "Stripe" })
    expect(
      within(stripe).getByRole("radio", { name: "Shared account" }),
    ).toBeChecked()
    await user.type(
      within(stripe).getByLabelText("Authorization token for Stripe"),
      " secret-token ",
    )
    // Availability starts on On request, as a server added by URL does.
    expect(
      within(stripe).getByRole("radio", { name: /^On request/ }),
    ).toBeChecked()
    await user.click(
      within(stripe).getByRole("radio", { name: /^Every request/ }),
    )
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    const outcomes = await screen.findByRole("list", { name: "What was added" })
    expect(
      screen.getByRole("heading", { name: "2 of 3 added to Alpha" }),
    ).toBeInTheDocument()
    const rows = within(outcomes).getAllByRole("listitem")
    expect(rows[0]).toHaveTextContent("Linear")
    expect(rows[0]).toHaveTextContent("their own account")
    expect(rows[1]).toHaveTextContent("NOT ADDED")
    expect(rows[1]).toHaveTextContent(
      "This workspace already holds 50 MCP servers",
    )
    expect(rows[2]).toHaveTextContent("CONNECTED")

    const sent = creates(calls)
    expect(
      sent.every((call) =>
        call.url.endsWith(`/workspaces/${WORKSPACE}/mcp-servers`),
      ),
    ).toBe(true)
    expect(sent.map((call) => call.body)).toEqual([
      {
        name: "Linear",
        url: LINEAR.url,
        enabled: true,
        credential_mode: "per_user",
        attach_by_default: false,
      },
      {
        name: "Sentry 2",
        url: SENTRY.url,
        enabled: true,
        credential_mode: "shared",
        attach_by_default: false,
      },
      {
        name: "Stripe",
        url: STRIPE.url,
        authorization_token: "secret-token",
        enabled: true,
        credential_mode: "shared",
        attach_by_default: true,
      },
    ])
    // The probes asked each server with no credential at all.
    const probed = calls.filter((call) => call.url.endsWith("/check"))
    expect(probed.every((call) => call.body?.authorization_token === "")).toBe(
      true,
    )
  })

  it("keeps the mode an admin picks over the suggestion", async () => {
    const calls = mockApi({
      probes: {
        [LINEAR.url]: workspaceMcpServerHealth({
          status: "failing",
          error: "unauthorized",
        }),
      },
    })
    const user = userEvent.setup()
    renderDialog()
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Linear" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    const linear = screen.getByRole("region", { name: "Linear" })
    await waitFor(() =>
      expect(
        within(linear).getByRole("radio", { name: "Personal accounts" }),
      ).toBeChecked(),
    )

    await user.click(
      within(linear).getByRole("radio", { name: "Shared account" }),
    )
    await user.type(
      within(linear).getByLabelText("Authorization token for Linear"),
      "lin_api_key",
    )
    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("list", { name: "What was added" })

    expect(creates(calls)[0].body).toMatchObject({
      credential_mode: "shared",
      authorization_token: "lin_api_key",
    })
  })

  it("says up front that sign-in servers cannot be added where the deployment cannot sign anyone in", async () => {
    const reason =
      "Signing in to MCP servers is not set up on this Otari deployment yet."
    const calls = mockApi({
      probes: {
        [LINEAR.url]: workspaceMcpServerHealth({
          status: "failing",
          error: "unauthorized",
        }),
      },
    })
    const user = userEvent.setup()
    renderDialog([], undefined, reason)

    // Said on the browse step, before anything is picked.
    expect(await screen.findByText(reason)).toBeInTheDocument()
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Linear" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Sentry" }))
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))

    // Said once more on the review step, then marked on the server that needs it.
    expect(screen.getByText(reason)).toBeInTheDocument()
    const linear = screen.getByRole("region", { name: "Linear" })
    expect(
      await within(linear).findByText(
        "Linear asks each person to sign in, which this deployment cannot do yet.",
      ),
    ).toBeInTheDocument()
    expect(
      within(linear).getByRole("radio", { name: "Personal accounts" }),
    ).toBeDisabled()
    expect(
      within(linear).getByRole("radio", { name: "Shared account" }),
    ).toBeChecked()
    // A server that answers without a sign-in carries no warning.
    const sentry = screen.getByRole("region", { name: "Sentry" })
    expect(within(sentry).queryByText(/asks each person/)).toBeNull()

    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("list", { name: "What was added" })
    expect(creates(calls).map((call) => call.body?.credential_mode)).toEqual([
      "shared",
      "shared",
    ])
  })

  it("explains the turned-off choice when it opens straight on a pick, and drops a Personal choice made before", async () => {
    const reason =
      "Signing in to MCP servers is not set up on this Otari deployment yet."
    const calls = mockApi()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const dialog = (signInUnavailable?: string) => (
      <QueryClientProvider client={client}>
        <McpCatalogDialog
          isOpen
          onOpenChange={() => {}}
          workspaceId={WORKSPACE}
          workspaceName="Alpha"
          existing={[]}
          initialPicks={[
            {
              name: SENTRY.name,
              title: SENTRY.title,
              description: "",
              url: SENTRY.url,
              requiresToken: false,
              logoUrl: "",
              logoTone: null,
              isOfficial: true,
            },
          ]}
          signInUnavailable={signInUnavailable}
        />
      </QueryClientProvider>
    )
    const user = userEvent.setup()
    // The workspace's server list, which carries the reason, has not answered yet.
    const { rerender } = render(dialog())
    const sentry = screen.getByRole("region", { name: "Sentry" })
    await user.click(
      within(sentry).getByRole("radio", { name: "Personal accounts" }),
    )

    rerender(dialog(reason))

    expect(screen.getByText(reason)).toBeInTheDocument()
    expect(
      within(sentry).getByRole("radio", { name: "Personal accounts" }),
    ).toBeDisabled()
    expect(
      within(sentry).getByRole("radio", { name: "Shared account" }),
    ).toBeChecked()
    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("list", { name: "What was added" })
    expect(creates(calls)[0].body?.credential_mode).toBe("shared")
  })

  it("will not add two servers under one name", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog()
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Linear" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Sentry" }))
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))

    const [first] = screen.getAllByRole("textbox", { name: /^Name/ })
    await user.clear(first)
    await user.type(first, "Sentry")

    expect(
      screen.getAllByText("Two servers in this list have this name."),
    ).toHaveLength(2)
    expect(screen.getByRole("button", { name: "Confirm" })).toBeDisabled()

    await user.click(screen.getByRole("button", { name: "Back" }))
    expect(
      screen.getByRole("checkbox", { name: "Select Linear" }),
    ).toBeChecked()
    expect(creates(calls)).toEqual([])
  })

  it("keeps a pick's name, token and sign-in mode when going back for one more", async () => {
    // Back is how the reader adds one more, and what they typed for what they
    // already chose is still theirs.
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog()
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Linear" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))

    const linear = screen.getByRole("region", { name: "Linear" })
    await user.click(
      within(linear).getByRole("radio", { name: "Shared account" }),
    )
    await user.type(
      within(linear).getByLabelText("Authorization token for Linear"),
      "lin-secret",
    )
    const name = within(linear).getByRole("textbox", { name: /^Name/ })
    await user.clear(name)
    await user.type(name, "Linear production")

    await user.click(screen.getByRole("button", { name: "Back" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))

    const kept = screen.getByRole("region", { name: "Linear" })
    expect(within(kept).getByRole("textbox", { name: /^Name/ })).toHaveValue(
      "Linear production",
    )
    expect(
      within(kept).getByRole("radio", { name: "Shared account" }),
    ).toBeChecked()
    expect(
      within(kept).getByLabelText("Authorization token for Linear production"),
    ).toHaveValue("lin-secret")
    // The new pick starts on a name of its own.
    expect(
      within(screen.getByRole("region", { name: "Sentry" })).getByRole(
        "textbox",
        { name: /^Name/ },
      ),
    ).toHaveValue("Sentry")

    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("list", { name: "What was added" })
    const linearCall = creates(calls).find(
      (call) => call.body?.url === LINEAR.url,
    )
    expect(linearCall?.body).toMatchObject({
      name: "Linear production",
      credential_mode: "shared",
      authorization_token: "lin-secret",
    })
  })

  it("pages through search results on the gateway", async () => {
    const many = Array.from({ length: 30 }, (_, index) =>
      mcpCatalogServer({
        id: `id-${index}`,
        name: `io.example/s${index}`,
        title: `Server ${String(index).padStart(2, "0")}`,
        url: `https://s${index}.example/mcp`,
      }),
    )
    const calls = mockApi({ servers: many })
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })

    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "server",
    )
    await screen.findByText("Server 00")
    await user.click(
      screen.getByRole("button", { name: "Next page, catalog servers" }),
    )

    expect(await screen.findByText("Server 25")).toBeInTheDocument()
    expect(calls.some((call) => call.url.includes("skip=25&limit=25"))).toBe(
      true,
    )
  })

  it("counts and pages what is on screen once servers are picked", async () => {
    const many = Array.from({ length: 30 }, (_, index) =>
      mcpCatalogServer({
        id: `id-${index}`,
        name: `io.example/s${index}`,
        title: `Server ${String(index).padStart(2, "0")}`,
        url: `https://s${index}.example/mcp`,
      }),
    )
    const calls = mockApi({ servers: many })
    const user = userEvent.setup()
    renderDialog()
    await screen.findByRole("list", { name: "Popular" })
    await user.type(
      screen.getByRole("searchbox", { name: "Search the catalog" }),
      "server",
    )
    expect(await screen.findByText("1–25 of 30")).toBeInTheDocument()

    for (const title of ["Server 00", "Server 01"]) {
      await user.click(
        screen.getByRole("checkbox", { name: `Select ${title}` }),
      )
    }

    // The picks leave the page and the count on the gateway, not just the screen.
    expect(await screen.findByText("1–25 of 28")).toBeInTheDocument()
    const results = screen.getByRole("list", { name: "Results" })
    expect(within(results).getAllByRole("listitem")).toHaveLength(25)
    expect(within(results).queryByText("Server 00")).toBeNull()
    expect(
      calls.some(
        (call) =>
          call.url.includes("exclude=io.example%2Fs0") &&
          call.url.includes("exclude=io.example%2Fs1"),
      ),
    ).toBe(true)

    await user.click(
      screen.getByRole("button", { name: "Next page, catalog servers" }),
    )
    expect(await screen.findByText("26–28 of 28")).toBeInTheDocument()
    expect(
      within(screen.getByRole("list", { name: "Results" })).getByText(
        "Server 27",
      ),
    ).toBeInTheDocument()
  })
  it("asks a workspace's own admin nothing, and adds to the workspace", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog()

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    expect(screen.queryByRole("radiogroup", { name: "Add to" })).toBeNull()

    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", { name: "1 of 1 added to Alpha" })
    expect(creates(calls).map((call) => call.url)).toEqual([
      `/api/v1/workspaces/${WORKSPACE}/mcp-servers`,
    ])
    expect(calls.some((call) => call.url === LOOKUP)).toBe(false)
  })

  it("adds for the whole organization by default, folding the copies on the same account", async () => {
    const keeps = mcpServerFoldCandidate({
      server_id: "aaaaaaaa-0000-0000-0000-000000000001",
      workspace_name: "Beta",
      name: "sentry",
      credential_mode: "shared",
      same_credential: true,
      signed_in: 0,
      keep_sign_in: 0,
    })
    const ownToken = mcpServerFoldCandidate({
      server_id: "aaaaaaaa-0000-0000-0000-000000000002",
      workspace_id: "bbbbbbbb-0000-0000-0000-000000000002",
      workspace_name: "Gamma",
      name: "errors",
      credential_mode: "shared",
      same_credential: false,
      signed_in: 0,
      keep_sign_in: 0,
      replaces_shared_credential: true,
    })
    const calls = mockApi({ copies: { [SENTRY.url]: [keeps, ownToken] } })
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    expect(
      screen.getByRole("heading", { name: "Add Sentry to your organization" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("radio", { name: /Whole organization/ }),
    ).toBeChecked()
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    const copies = await screen.findByRole("list", {
      name: "Workspace copies of Sentry",
    })
    expect(
      within(copies).getByRole("checkbox", { name: "Beta: sentry" }),
    ).toBeChecked()
    expect(
      within(copies).getByRole("checkbox", { name: "Gamma: errors" }),
    ).not.toBeChecked()
    expect(
      within(copies).getByText(
        "Its shared account or token will be replaced by the organization's.",
      ),
    ).toBeVisible()
    expect(calls.filter((call) => call.url === LOOKUP)).toEqual([
      {
        url: LOOKUP,
        method: "POST",
        body: { url: SENTRY.url, credential_mode: "shared", with_token: false },
      },
    ])
    expect(creates(calls)).toEqual([])

    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", {
      name: "1 of 1 added to your organization",
    })
    expect(creates(calls)).toEqual([
      expect.objectContaining({
        url: "/api/v1/organizations/me/mcp-servers",
        body: expect.objectContaining({
          name: "Sentry",
          fold_server_ids: [keeps.server_id],
        }),
      }),
    ])
  })

  it("adds for the whole organization with no fold step when no workspace has a copy", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", {
      name: "1 of 1 added to your organization",
    })
    expect(creates(calls).map((call) => call.url)).toEqual([
      "/api/v1/organizations/me/mcp-servers",
    ])
    expect(creates(calls)[0].body).not.toHaveProperty("fold_server_ids")
  })

  it("adds to the workspace when an organization admin picks it, reading no copies", async () => {
    const calls = mockApi({
      copies: { [SENTRY.url]: [mcpServerFoldCandidate()] },
    })
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    await user.click(screen.getByRole("radio", { name: /This workspace/ }))
    expect(
      screen.getByRole("heading", { name: "Add Sentry to Alpha" }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", { name: "1 of 1 added to Alpha" })
    expect(creates(calls).map((call) => call.url)).toEqual([
      `/api/v1/workspaces/${WORKSPACE}/mcp-servers`,
    ])
    expect(calls.some((call) => call.url === LOOKUP)).toBe(false)
  })

  it("reads every pick's copies again on each Confirm, the ones that answered before too", async () => {
    const added = mcpServerFoldCandidate({
      server_id: "aaaaaaaa-0000-0000-0000-000000000001",
      workspace_name: "Beta",
      name: "sentry",
      credential_mode: "shared",
      same_credential: true,
      signed_in: 0,
      keep_sign_in: 0,
    })
    const calls = mockApi()
    const answer = vi.mocked(globalThis.fetch).getMockImplementation()
    let linearFails = true
    let sentryCopies: McpServerFoldCandidate[] = []
    vi.mocked(globalThis.fetch).mockImplementation(async (input, init) => {
      const url = String(input)
      const body = JSON.parse(String(init?.body ?? "{}"))
      if (url === LOOKUP && body.url === LINEAR.url && linearFails) {
        calls.push({ url, method: "POST", body })
        return Response.json({ detail: "Try later." }, { status: 503 })
      }
      if (url === LOOKUP && body.url === SENTRY.url) {
        calls.push({ url, method: "POST", body })
        return Response.json({ data: sentryCopies })
      }
      return answer?.(input, init) as Promise<Response>
    })
    const reads = (url: string) =>
      calls.filter((call) => call.url === LOOKUP && call.body?.url === url)
        .length
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Linear" }))
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    expect(
      await screen.findByText(
        "Could not look for copies of Linear: Try later. Nothing was added. Confirm looks again.",
      ),
    ).toBeVisible()
    expect(creates(calls)).toEqual([])

    // Another admin's workspace adds a copy of Sentry meanwhile.
    sentryCopies = [added]
    linearFails = false
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    const copies = await screen.findByRole("list", {
      name: "Workspace copies of Sentry",
    })
    expect(
      within(copies).getByRole("checkbox", { name: "Beta: sentry" }),
    ).toBeChecked()
    expect(reads(SENTRY.url)).toBe(2)
    expect(reads(LINEAR.url)).toBe(2)
    expect(creates(calls)).toEqual([])
  })

  it("says an add whose answer was lost may have been made, apart from a refused one", async () => {
    const calls = mockApi({ created: { Linear: "Name in use." } })
    const answer = vi.mocked(globalThis.fetch).getMockImplementation()
    vi.mocked(globalThis.fetch).mockImplementation(async (input, init) => {
      const body = JSON.parse(String(init?.body ?? "{}"))
      if (String(input).endsWith("/mcp-servers") && body.name === "Sentry") {
        calls.push({ url: String(input), method: "POST", body })
        throw new TypeError("Failed to fetch")
      }
      return answer?.(input, init) as Promise<Response>
    })
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Linear" }))
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    const added = await screen.findByRole("list", { name: "What was added" })
    const rows = within(added).getAllByRole("listitem")
    expect(rows[0]).toHaveTextContent("NOT CONFIRMED")
    expect(rows[0]).toHaveTextContent(/may have been added anyway/)
    expect(rows[1]).toHaveTextContent("NOT ADDED")
    expect(rows[1]).toHaveTextContent("Name in use.")
    // Neither is counted as added: one was refused, and the other is not known to be stored.
    expect(
      screen.getByRole("heading", {
        name: "0 of 2 added to your organization",
      }),
    ).toBeInTheDocument()
  })

  it("keeps a batch going to the workspace when organization access arrives mid-review", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const dialog = (canAddForOrganization: boolean) => (
      <QueryClientProvider client={client}>
        <McpCatalogDialog
          isOpen
          onOpenChange={() => {}}
          workspaceId={WORKSPACE}
          workspaceName="Alpha"
          existing={[]}
          canAddForOrganization={canAddForOrganization}
        />
      </QueryClientProvider>
    )
    const { rerender } = render(dialog(false))

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    rerender(dialog(true))

    expect(screen.getByRole("radio", { name: /This workspace/ })).toBeChecked()
    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("heading", { name: "1 of 1 added to Alpha" })
    expect(creates(calls)).toEqual([
      expect.objectContaining({
        url: `/api/v1/workspaces/${WORKSPACE}/mcp-servers`,
      }),
    ])
    expect(calls.some((call) => call.url === LOOKUP)).toBe(false)
  })

  it("keeps a batch reviewed for the organization there once that access ends, until the admin picks the workspace", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const dialog = (canAddForOrganization: boolean) => (
      <QueryClientProvider client={client}>
        <McpCatalogDialog
          isOpen
          onOpenChange={() => {}}
          workspaceId={WORKSPACE}
          workspaceName="Alpha"
          existing={[]}
          canAddForOrganization={canAddForOrganization}
        />
      </QueryClientProvider>
    )
    const { rerender } = render(dialog(true))

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    rerender(dialog(false))

    expect(
      screen.getByText(
        /You can no longer add servers for the whole organization/,
      ),
    ).toBeVisible()
    expect(screen.getByRole("button", { name: "Confirm" })).toBeDisabled()

    await user.click(screen.getByRole("radio", { name: /This workspace/ }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("heading", { name: "1 of 1 added to Alpha" })
    expect(creates(calls)).toEqual([
      expect.objectContaining({
        url: `/api/v1/workspaces/${WORKSPACE}/mcp-servers`,
      }),
    ])
    expect(calls.some((call) => call.url === LOOKUP)).toBe(false)
  })

  it("offers a workspace copy under only the first of two picks at its URL", async () => {
    const twin = mcpCatalogServer({
      id: "66666666-6666-6666-6666-666666666666",
      name: "io.example/sentry-eu",
      title: "Sentry EU",
      url: SENTRY.url,
    })
    const copy = mcpServerFoldCandidate({
      server_id: "aaaaaaaa-0000-0000-0000-000000000001",
      workspace_name: "Beta",
      name: "sentry",
      credential_mode: "shared",
      same_credential: true,
      signed_in: 0,
      keep_sign_in: 0,
    })
    const calls = mockApi({
      popular: [SENTRY, twin],
      servers: [SENTRY, twin],
      copies: { [SENTRY.url]: [copy] },
    })
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "Select Sentry EU" }))
    await user.click(screen.getByRole("button", { name: "Add 2 servers" }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("list", { name: "Workspace copies of Sentry" })
    expect(
      screen.queryByRole("list", { name: "Workspace copies of Sentry EU" }),
    ).toBeNull()
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", {
      name: "2 of 2 added to your organization",
    })
    expect(creates(calls).map((call) => call.body?.fold_server_ids)).toEqual([
      [copy.server_id],
      undefined,
    ])
  })

  it("does not add to the workspace a batch reviewed for the organization once that access ends", async () => {
    const calls = mockApi({
      copies: {
        [SENTRY.url]: [mcpServerFoldCandidate({ credential_mode: "shared" })],
      },
    })
    const user = userEvent.setup()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const dialog = (canAddForOrganization: boolean) => (
      <QueryClientProvider client={client}>
        <McpCatalogDialog
          isOpen
          onOpenChange={() => {}}
          workspaceId={WORKSPACE}
          workspaceName="Alpha"
          existing={[]}
          canAddForOrganization={canAddForOrganization}
        />
      </QueryClientProvider>
    )
    const { rerender } = render(dialog(true))

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    await user.click(screen.getByRole("button", { name: "Confirm" }))
    await screen.findByRole("list", { name: "Workspace copies of Sentry" })
    rerender(dialog(false))

    expect(
      screen.getByText(
        /You can no longer add servers for the whole organization/,
      ),
    ).toBeVisible()
    expect(screen.getByRole("button", { name: "Confirm" })).toBeDisabled()
    expect(creates(calls)).toEqual([])
  })

  it("tells the copy lookup when a pick brings a token of its own", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderDialog([], undefined, undefined, true)

    await user.click(
      await screen.findByRole("checkbox", { name: "Select Sentry" }),
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    await user.type(
      screen.getByLabelText("Authorization token for Sentry"),
      "sntrys_token",
    )
    await user.click(screen.getByRole("button", { name: "Confirm" }))

    await screen.findByRole("heading", {
      name: "1 of 1 added to your organization",
    })
    expect(calls.find((call) => call.url === LOOKUP)?.body).toEqual({
      url: SENTRY.url,
      credential_mode: "shared",
      with_token: true,
    })
  })
})
