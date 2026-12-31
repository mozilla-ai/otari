import { readFileSync } from "node:fs"
import { join } from "node:path"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactNode } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { WorkspaceWebSearchConfig, WorkspaceWebSearchKeys } from "@/client"
import {
  MAX_RESULTS,
  WorkspaceWebSearchCard,
} from "@/features/tools/WorkspaceWebSearchCard"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { organizationContext, workspaceWebSearchConfig } from "@/tests/fixtures"

const ALPHA = "11111111-1111-1111-1111-111111111111"
const SWITCH = "Allow web access"
const NO_KEYS: WorkspaceWebSearchKeys = {
  data: [],
  count: 0,
  search_provider: "exa",
  fetch_provider: "builtin",
}

/** The keys read and the provider catalog, which every mock answers the same way. */
function keysAnswer(url: string): Response | undefined {
  if (url.includes("/web-search-keys")) return Response.json(NO_KEYS)
  if (url.includes("/search-tools/providers")) return Response.json([])
  return undefined
}

function mockApi({
  memberships = [{ workspace_id: ALPHA, name: "Alpha", role: "admin" }],
  config = workspaceWebSearchConfig({ workspace_id: ALPHA }),
  keys = NO_KEYS,
}: {
  memberships?: { workspace_id: string; name: string; role: string }[]
  config?: WorkspaceWebSearchConfig
  keys?: WorkspaceWebSearchKeys
} = {}) {
  const calls: { url: string; method: string; body: unknown }[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    // Ahead of the config, whose path is a prefix of this one.
    if (url.includes("/web-search-keys")) {
      return Response.json(keys)
    }
    if (url.includes("/search-tools/providers")) {
      return Response.json([])
    }
    if (url.includes("/web-search")) {
      calls.push({
        url,
        method,
        body:
          typeof init?.body === "string" ? JSON.parse(init.body) : init?.body,
      })
      return Response.json(config)
    }
    return Response.json(
      organizationContext({ workspace_memberships: memberships }),
    )
  })
  return calls
}

function renderCard({
  leading,
  isAvailable = true,
}: {
  leading?: ReactNode
  isAvailable?: boolean
} = {}) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <SelectedWorkspaceProvider>
        <WorkspaceWebSearchCard leading={leading} isAvailable={isAvailable} />
      </SelectedWorkspaceProvider>
    </QueryClientProvider>,
  )
}

// Every control is disabled until the row has arrived, so a save cannot race
// the load that would overwrite the field under it. That is the signal to wait
// on before typing.
async function renderLoaded(opts?: Parameters<typeof renderCard>[0]) {
  renderCard(opts)
  await waitFor(() =>
    expect(screen.getByRole("switch", { name: SWITCH })).toBeEnabled(),
  )
}

/** Loaded, with the narrowing rows under Advanced shown. */
async function renderOpen(user: ReturnType<typeof userEvent.setup>) {
  await renderLoaded()
  await user.click(screen.getByRole("button", { name: "Advanced" }))
}

/** The one PUT body, once the write has gone out. */
async function putBody(calls: { method: string; body: unknown }[]) {
  await waitFor(() =>
    expect(calls.some((call) => call.method === "PUT")).toBe(true),
  )
  return calls.filter((call) => call.method === "PUT").at(-1)?.body
}

const allowed = (extra: Partial<WorkspaceWebSearchConfig> = {}) =>
  workspaceWebSearchConfig({
    workspace_id: ALPHA,
    configured: true,
    enabled: true,
    ...extra,
  })

describe("WorkspaceWebSearchCard", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("reads a workspace with no row as allowed, with the narrowing folded away", async () => {
    mockApi()
    await renderLoaded()

    expect(screen.getByRole("switch", { name: SWITCH })).toBeChecked()
    expect(screen.getByRole("button", { name: "Advanced" })).toHaveAttribute(
      "aria-expanded",
      "false",
    )
    // The purpose hint is left to the API.
    expect(screen.queryByText("Prompt hint")).toBeNull()
  })

  it("shows a blocked row switched off, with nothing to narrow", async () => {
    mockApi({ config: allowed({ enabled: false }) })
    const user = userEvent.setup()
    await renderOpen(user)

    expect(screen.getByRole("switch", { name: SWITCH })).not.toBeChecked()
    expect(
      screen.getByLabelText("Max results for this workspace"),
    ).toBeDisabled()
  })

  it("shows a stored row's ceiling and domain lists", async () => {
    mockApi({
      config: allowed({
        max_results: 3,
        allowed_domains: ["arxiv.org", "wikipedia.org"],
        blocked_domains: ["example.invalid"],
      }),
    })
    const user = userEvent.setup()
    await renderOpen(user)

    expect(screen.getByLabelText("Max results for this workspace")).toHaveValue(
      "3",
    )
    expect(screen.getByLabelText("Allowed domains")).toHaveValue(
      "arxiv.org, wikipedia.org",
    )
    expect(screen.getByLabelText("Blocked domains")).toHaveValue(
      "example.invalid",
    )
  })

  it("blocks the moment the switch flips, with no Save button anywhere", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(screen.getByRole("switch", { name: SWITCH }))

    expect(await putBody(calls)).toMatchObject({ enabled: false })
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull()
  })

  it("drops a blocked row that narrows nothing when allowed again", async () => {
    const calls = mockApi({ config: allowed({ enabled: false }) })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(screen.getByRole("switch", { name: SWITCH }))

    await waitFor(() =>
      expect(calls.some((call) => call.method === "DELETE")).toBe(true),
    )
    expect(calls.some((call) => call.method === "PUT")).toBe(false)
  })

  it("keeps a blocked row's narrowing, including fields set over the API, when allowed again", async () => {
    const calls = mockApi({
      config: allowed({
        enabled: false,
        purpose_hint: "Official docs",
        provider_options: { search_depth: "advanced" },
      }),
    })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(screen.getByRole("switch", { name: SWITCH }))

    expect(await putBody(calls)).toMatchObject({
      enabled: true,
      purpose_hint: "Official docs",
      provider_options: { search_depth: "advanced" },
    })
    expect(calls.some((call) => call.method === "DELETE")).toBe(false)
  })

  it("saves a ceiling and a domain list when the field is left", async () => {
    const calls = mockApi({ config: allowed() })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Max results for this workspace"),
      "4",
    )
    await user.tab()
    await waitFor(() =>
      expect(calls.find((call) => call.method === "PUT")?.body).toMatchObject({
        enabled: true,
        max_results: 4,
      }),
    )

    await user.type(
      screen.getByLabelText("Blocked domains"),
      "Bad.Example, , other.example",
    )
    await user.tab()

    await waitFor(() =>
      expect(
        calls.filter((call) => call.method === "PUT").at(-1)?.body,
      ).toMatchObject({
        // Normalized and de-blanked here so the server is not asked to store a
        // domain named "".
        blocked_domains: ["bad.example", "other.example"],
      }),
    )
  })

  it("narrows a workspace with no row by storing an enabled one", async () => {
    // No row reads as on here, so the first narrowing creates the row on.
    const calls = mockApi()
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Allowed domains"),
      "arxiv.org{Enter}",
    )

    expect(await putBody(calls)).toMatchObject({
      enabled: true,
      allowed_domains: ["arxiv.org"],
    })
  })

  it("takes a ceiling above 20, since the gateway sets none of its own", async () => {
    const calls = mockApi({ config: allowed() })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Max results for this workspace"),
      "50",
    )
    await user.tab()

    expect(
      ((await putBody(calls)) as { max_results: number }).max_results,
    ).toBe(50)
  })

  it("refuses a ceiling the server cannot store without asking it", async () => {
    const calls = mockApi({ config: allowed() })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Max results for this workspace"),
      "3000000000",
    )
    await user.tab()

    expect(
      await screen.findByText(
        `A whole number of results from 1 to ${MAX_RESULTS}.`,
      ),
    ).toBeInTheDocument()
    expect(calls.some((call) => call.method === "PUT")).toBe(false)
  })

  it("refuses a domain that is not a bare hostname without asking the server", async () => {
    // The server matches an entry against a result URL's hostname, so a scheme
    // or a path matches nothing: on a block-list that is a guardrail that reads
    // as set and blocks nothing.
    const calls = mockApi({ config: allowed() })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Blocked domains"),
      "https://evil.example",
    )
    await user.tab()

    expect(
      await screen.findByText(/is not a bare hostname/),
    ).toBeInTheDocument()
    expect(calls.some((call) => call.method === "PUT")).toBe(false)
  })

  it("keeps every control disabled when the initial read failed, so a change cannot drop a stored row", async () => {
    const calls: { url: string; method: string }[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      const keys = keysAnswer(url)
      if (keys) return keys
      if (url.includes("/web-search")) {
        calls.push({ url, method: init?.method ?? "GET" })
        return new Response("boom", { status: 500 })
      }
      return Response.json(
        organizationContext({
          workspace_memberships: [
            { workspace_id: ALPHA, name: "Alpha", role: "admin" },
          ],
        }),
      )
    })
    const user = userEvent.setup()
    renderCard()

    await waitFor(() =>
      expect(screen.getByRole("switch", { name: SWITCH })).toBeDisabled(),
    )
    await user.click(screen.getByRole("button", { name: "Advanced" }))
    expect(
      screen.getByLabelText("Max results for this workspace"),
    ).toBeDisabled()
    expect(calls.some((call) => call.method === "DELETE")).toBe(false)
  })

  it("switches off and explains when neither tool can run here", async () => {
    mockApi({
      config: workspaceWebSearchConfig({
        workspace_id: ALPHA,
        web_search_configured: false,
      }),
    })
    renderCard({ isAvailable: false })

    expect(
      await screen.findByText(/Neither tool can run on this deployment/),
    ).toBeInTheDocument()
    const toggle = screen.getByRole("switch", { name: SWITCH })
    expect(toggle).not.toBeChecked()
    expect(toggle).toBeDisabled()
  })

  it("stays usable where only the workspace's organization key can search", async () => {
    // The server's answer for this workspace counts its organization's search key.
    mockApi({
      config: workspaceWebSearchConfig({
        workspace_id: ALPHA,
        web_search_configured: true,
      }),
    })
    renderCard({ isAvailable: false })

    const toggle = await screen.findByRole("switch", { name: SWITCH })
    await waitFor(() => expect(toggle).toBeEnabled())
    expect(toggle).toBeChecked()
    expect(
      screen.queryByText(/Neither tool can run on this deployment/),
    ).toBeNull()
  })

  describe("where a workspace with no row is off", () => {
    const optIn = (extra: Partial<WorkspaceWebSearchConfig> = {}) =>
      workspaceWebSearchConfig({
        workspace_id: ALPHA,
        default_enabled: false,
        enabled: false,
        ...extra,
      })

    it("reads no row as off", async () => {
      mockApi({ config: optIn() })
      await renderLoaded()

      expect(screen.getByRole("switch", { name: SWITCH })).not.toBeChecked()
    })

    it("turns on by storing an enabled row", async () => {
      const calls = mockApi({ config: optIn() })
      const user = userEvent.setup()
      await renderLoaded()

      await user.click(screen.getByRole("switch", { name: SWITCH }))

      expect(await putBody(calls)).toMatchObject({ enabled: true })
      expect(calls.some((call) => call.method === "DELETE")).toBe(false)
    })

    it("turns off by dropping a row that narrows nothing else", async () => {
      const calls = mockApi({
        config: optIn({ configured: true, enabled: true }),
      })
      const user = userEvent.setup()
      await renderLoaded()

      expect(screen.getByRole("switch", { name: SWITCH })).toBeChecked()
      await user.click(screen.getByRole("switch", { name: SWITCH }))

      await waitFor(() =>
        expect(calls.some((call) => call.method === "DELETE")).toBe(true),
      )
      expect(calls.some((call) => call.method === "PUT")).toBe(false)
    })

    it("turns off by storing a disabled row where the row narrows something", async () => {
      const calls = mockApi({
        config: optIn({ configured: true, enabled: true, max_results: 3 }),
      })
      const user = userEvent.setup()
      await renderLoaded()

      await user.click(screen.getByRole("switch", { name: SWITCH }))

      expect(await putBody(calls)).toMatchObject({
        enabled: false,
        max_results: 3,
      })
      expect(calls.some((call) => call.method === "DELETE")).toBe(false)
    })
  })

  it.each([
    [true, "Yes"],
    [false, "No"],
  ])(
    "shows a member whether their workspace allows it, without reading the row (enabled %s)",
    async (enabled, answer) => {
      // Row reads take the management role server-side, so asking would earn a
      // 403. The playground's per-workspace answer is what a member may read.
      const configRequests: string[] = []
      vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
        const url = String(input)
        const keys = keysAnswer(url)
        if (keys) return keys
        if (url.includes("/web-search")) {
          configRequests.push(url)
          return new Response("forbidden", { status: 403 })
        }
        if (url.includes("/playground/tools")) {
          return Response.json({
            web_search: {
              configured: true,
              enabled,
              reason: enabled ? null : "Turned off for this workspace.",
            },
            code_execution: { configured: false, enabled: false, reason: null },
            mcp_servers: [],
          })
        }
        return Response.json(
          organizationContext({
            role: "member",
            workspace_memberships: [
              { workspace_id: ALPHA, name: "Alpha", role: "member" },
            ],
          }),
        )
      })
      renderCard({ leading: <div>tool rows</div> })

      expect(await screen.findByText("Allowed in Alpha")).toBeInTheDocument()
      expect(screen.getByText(answer)).toBeInTheDocument()
      expect(screen.getByText("tool rows")).toBeInTheDocument()
      expect(screen.queryByRole("switch")).toBeNull()
      expect(configRequests).toEqual([])
    },
  )

  it("does not let a second row's save revert the first", async () => {
    // Autosave is what opens this: every control has its own save state, so two
    // rows can be in flight at once, and a PUT body built from the last value
    // the *query* returned still holds the pre-first-write state.
    const bodies: Record<string, unknown>[] = []
    let releaseFirst: (() => void) | undefined
    let row = allowed()
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      const keys = keysAnswer(url)
      if (keys) return keys
      if (!url.includes("/web-search")) {
        return Response.json(
          organizationContext({
            workspace_memberships: [
              { workspace_id: ALPHA, name: "Alpha", role: "admin" },
            ],
          }),
        )
      }
      if ((init?.method ?? "GET") !== "PUT") {
        return Response.json(row)
      }
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>
      bodies.push(body)
      if (bodies.length === 1) {
        await new Promise<void>((resolve) => {
          releaseFirst = resolve
        })
      }
      row = allowed(body)
      return Response.json(row)
    })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(screen.getByLabelText("Allowed domains"), "arxiv.org")
    await user.tab()
    await waitFor(() => expect(bodies).toHaveLength(1))

    // The first write has not answered yet, so the query still holds the row
    // without the allowed list on it.
    await user.type(screen.getByLabelText("Blocked domains"), "evil.example")
    await user.tab()
    releaseFirst?.()

    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1]).toMatchObject({
      allowed_domains: ["arxiv.org"],
      blocked_domains: ["evil.example"],
    })
  })

  it("keeps a change made elsewhere when saving after it", async () => {
    // Nothing on the page has read the row again since somebody else changed it.
    const bodies: Record<string, unknown>[] = []
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    let row = allowed()
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      const keys = keysAnswer(url)
      if (keys) return keys
      if (!url.includes("/web-search")) {
        return Response.json(
          organizationContext({
            workspace_memberships: [
              { workspace_id: ALPHA, name: "Alpha", role: "admin" },
            ],
          }),
        )
      }
      if ((init?.method ?? "GET") !== "PUT") return Response.json(row)
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>
      bodies.push(body)
      row = allowed(body)
      return Response.json(row)
    })
    render(
      <QueryClientProvider client={client}>
        <SelectedWorkspaceProvider>
          <WorkspaceWebSearchCard />
        </SelectedWorkspaceProvider>
      </QueryClientProvider>,
    )
    const user = userEvent.setup()
    await waitFor(() =>
      expect(screen.getByRole("switch", { name: SWITCH })).toBeEnabled(),
    )
    await user.click(screen.getByRole("button", { name: "Advanced" }))

    await user.type(screen.getByLabelText("Allowed domains"), "arxiv.org")
    await user.tab()
    await waitFor(() => expect(bodies).toHaveLength(1))

    row = allowed({ ...row, blocked_domains: ["someone-else.example"] })
    await user.click(
      screen.getByRole("button", { name: /Who runs provider web search/ }),
    )
    await user.click(
      await screen.findByRole("option", { name: "Always Otari" }),
    )

    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1]).toMatchObject({
      search_executor: "otari",
      allowed_domains: ["arxiv.org"],
      blocked_domains: ["someone-else.example"],
    })
  })

  it("does not drop the row while a domain list just typed is still being saved", async () => {
    // Off is the default here, so the row as last read narrows nothing.
    let row = allowed({ default_enabled: false })
    let releaseSave = () => {}
    const saved = new Promise<void>((resolve) => {
      releaseSave = resolve
    })
    const calls = mockApi({ config: row })
    const spy = vi.mocked(globalThis.fetch)
    const previous = spy.getMockImplementation()
    spy.mockImplementation(async (input, init) => {
      const answer = await previous?.(input, init)
      if (!/\/web-search$/.test(String(input))) return answer as Response
      if (init?.method === "PUT") {
        await saved
        row = { ...row, ...JSON.parse(String(init.body)) }
      }
      return Response.json(row)
    })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(screen.getByLabelText("Blocked domains"), "example.invalid")
    await user.click(screen.getByRole("switch", { name: SWITCH }))
    releaseSave()

    const writes = () => calls.filter((call) => call.method !== "GET")
    await waitFor(() => expect(writes()).toHaveLength(2))
    expect(writes().map((call) => call.method)).toEqual(["PUT", "PUT"])
    expect(writes()[1].body).toMatchObject({
      enabled: false,
      blocked_domains: ["example.invalid"],
    })
  })

  it("keeps web access off when a domain list is saved behind the switch", async () => {
    let row = allowed()
    let release = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    const calls = mockApi({ config: row })
    const spy = vi.mocked(globalThis.fetch)
    const previous = spy.getMockImplementation()
    spy.mockImplementation(async (input, init) => {
      const answer = await previous?.(input, init)
      if (!/\/web-search$/.test(String(input))) return answer as Response
      if (init?.method === "PUT" || init?.method === "DELETE") {
        await held
        row = {
          ...row,
          ...JSON.parse(String(init.body ?? "{}")),
          configured: true,
        }
      }
      return Response.json(row)
    })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.click(screen.getByRole("switch", { name: SWITCH }))
    await user.type(screen.getByLabelText("Blocked domains"), "example.invalid")
    await user.tab()
    release()

    const writes = () => calls.filter((call) => call.method !== "GET")
    await waitFor(() => expect(writes()).toHaveLength(2))
    expect(writes()[1].body).toMatchObject({
      enabled: false,
      blocked_domains: ["example.invalid"],
    })
  })

  it("sends only the writable half of the row", async () => {
    // The stored shape also carries workspace_id, configured, the server's own
    // web_search_configured and two timestamps. None of them belongs in a PUT.
    const calls = mockApi({ config: allowed() })
    const user = userEvent.setup()
    await renderOpen(user)

    await user.type(
      screen.getByLabelText("Max results for this workspace"),
      "4",
    )
    await user.tab()

    expect(Object.keys((await putBody(calls)) as object).sort()).toEqual([
      "allowed_domains",
      "blocked_domains",
      "enabled",
      "fetch_executor",
      "max_results",
      "provider_options",
      "purpose_hint",
      "search_executor",
    ])
  })

  it("pins who runs a provider's own search, keeping the rest of the row", async () => {
    const calls = mockApi({
      config: allowed({
        blocked_domains: ["example.com"],
        fetch_executor: "provider",
      }),
    })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(
      screen.getByRole("button", { name: /Who runs provider web search/ }),
    )
    await user.click(
      await screen.findByRole("option", { name: "Always Otari" }),
    )

    expect(await putBody(calls)).toMatchObject({
      enabled: true,
      search_executor: "otari",
      fetch_executor: "provider",
      blocked_domains: ["example.com"],
    })
  })

  it("keeps a row that only pins when access is switched back to the default", async () => {
    const calls = mockApi({
      config: allowed({ enabled: false, search_executor: "otari" }),
    })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(screen.getByRole("switch", { name: SWITCH }))

    expect(await putBody(calls)).toMatchObject({
      enabled: true,
      search_executor: "otari",
    })
    expect(calls.some((call) => call.method === "DELETE")).toBe(false)
  })

  it("keeps its ceiling equal to the one the server enforces", () => {
    // Duplicated here because `openapi-typescript` drops `maximum` when it
    // generates `schema.ts`, so the spec is the only place both sides can be
    // compared. Without this, a change to the server's bound would leave the
    // form refusing values the server would take, or the other way round.
    const spec = JSON.parse(
      readFileSync(
        join(import.meta.dirname, "../../../../docs/public/openapi.json"),
        "utf8",
      ),
    ) as {
      components: {
        schemas: {
          WorkspaceWebSearchConfigUpdate: {
            properties: Record<string, { anyOf?: { maximum?: number }[] }>
          }
        }
      }
    }
    const properties =
      spec.components.schemas.WorkspaceWebSearchConfigUpdate.properties
    const ceiling = (field: string) =>
      properties[field]?.anyOf?.find((arm) => arm.maximum !== undefined)
        ?.maximum

    expect(ceiling("max_results")).toBe(MAX_RESULTS)
  })
})
