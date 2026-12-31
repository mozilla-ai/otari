import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  OrganizationContext,
  PlaygroundTools,
  ToolSettingField,
  ToolSettingsResponse,
  ToolsResponse,
} from "@/client"
import { CONTROL_LANE } from "@/design-system/layout/SettingRow"
import { ToolsGuardrailsPage } from "@/features/tools/ToolsGuardrailsPage"
import { API_ROOT } from "@/shared/api/client"
import {
  SelectedWorkspaceProvider,
  useSelectedWorkspace,
} from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  workspaceWebSearchConfig,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"
import { pickOption, selectTrigger } from "@/tests/select"

const FIELDS: ToolSettingField[] = [
  {
    key: "web_search_url",
    service: "web_search",
    type: "url",
    value: "http://searxng:8080",
    description: "Web search backend URL.",
  },
  {
    key: "web_search_engines",
    service: "web_search",
    type: "str",
    value: null,
    description: "Engine list.",
  },
  {
    key: "web_search_max_results",
    service: "web_search",
    type: "int",
    value: 5,
    description: "Result cap.",
  },
  {
    key: "web_search_extract",
    service: "web_search",
    type: "bool",
    value: null,
    description: "Extract page content.",
  },
  {
    key: "web_search_intercept",
    service: "web_search",
    type: "bool",
    value: null,
    description: "Claim provider-named web_search keywords.",
  },
  {
    key: "web_search_purpose_hint",
    service: "web_search",
    type: "str",
    value: null,
    description: "Purpose hint.",
  },
  {
    key: "sandbox_url",
    service: "sandbox",
    type: "url",
    value: null,
    description: "Sandbox backend URL.",
  },
  {
    key: "sandbox_session_image",
    service: "sandbox",
    type: "str",
    value: null,
    description: "Session image.",
  },
  {
    key: "sandbox_purpose_hint",
    service: "sandbox",
    type: "str",
    value: null,
    description: "Purpose hint.",
  },
  {
    key: "code_execution_executor",
    service: "sandbox",
    type: "str",
    value: null,
    description: "Who runs a provider-native code-execution declaration.",
    options: ["auto", "otari", "provider"],
  },
  {
    key: "guardrails_url",
    service: "guardrails",
    type: "url",
    value: "http://guardrails:8000",
    description: "Guardrails URL.",
  },
]

const RESPONSE: ToolSettingsResponse = {
  fields: FIELDS,
  sandbox_provider: "protocol",
}

// The server withholds the service endpoints from a non-operator, rather than
// masking them.
const TENANT_RESPONSE: ToolSettingsResponse = {
  fields: FIELDS.filter((field) => field.type !== "url"),
  sandbox_provider: null,
}

/** Every tool allowed in the workspace, with `overrides` applied. */
function workspaceTools(
  overrides: Partial<PlaygroundTools> = {},
): PlaygroundTools {
  const on = { configured: true, enabled: true, reason: null }
  return {
    web_search: on,
    web_fetch: on,
    code_execution: on,
    files: on,
    mcp_servers: [],
    ...overrides,
  }
}

// GET /v1/tools drives the "how to call this" card. `accepted_types` is what the
// deployment currently honors, so it is the interesting axis here.
const TOOLS: ToolsResponse = {
  object: "list",
  data: [
    {
      id: "otari_web_search",
      object: "tool",
      description: "Search the web for current information.",
      available: true,
      accepted_types: ["otari_web_search"],
      input_schema: {
        type: "object",
        properties: { query: { type: "string" } },
        required: ["query"],
      },
      example: { type: "otari_web_search" },
    },
    {
      id: "otari_web_fetch",
      object: "tool",
      description: "Retrieve bounded content from a public URL.",
      available: true,
      accepted_types: ["otari_web_fetch"],
      input_schema: {
        type: "object",
        properties: { url: { type: "string" } },
        required: ["url"],
      },
      example: { type: "otari_web_fetch" },
    },
    {
      id: "otari_code_execution",
      object: "tool",
      description: "Execute code in a sandboxed REPL.",
      available: false,
      accepted_types: ["otari_code_execution"],
      input_schema: {
        type: "object",
        properties: {
          language: { type: "string" },
          code: { type: "string" },
        },
        required: ["language", "code"],
      },
      example: { type: "otari_code_execution" },
    },
  ],
}

// Under a router, because the guardrails service links to the organization's
// own guardrails page.
function renderWithClient(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    </DeploymentProvider>,
    { url: "/tools" },
  ).then((result) => ({ ...result, client }))
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

interface MockOpts {
  /** The tool-settings body, for the tenant read that comes back without URLs. */
  settings?: ToolSettingsResponse
  patchStatus?: number
  patchDetail?: string
  testBody?: { ok: boolean; reason: string }
  tools?: ToolsResponse
  toolsStatus?: number
  // The caller's membership context, an operator's by default: the page gates
  // its deployment-wide reads on `deployment_operator`, so most tests here are
  // about the forms only an operator sees.
  context?: OrganizationContext
  /** What the selected workspace's requests may declare. */
  workspaceTools?: PlaygroundTools
  workspaceToolsStatus?: number
}

function mockApi(opts: MockOpts = {}) {
  let current = opts.settings ?? RESPONSE
  return vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse(opts.context ?? organizationContext())
      }
      // The workspace's view of its organization's search and fetch keys.
      if (url.includes("/web-search-keys")) {
        return jsonResponse({
          data: [],
          count: 0,
          search_provider: "exa",
          fetch_provider: "builtin",
        })
      }
      if (opts.workspaceToolsStatus && url.includes("/playground/tools")) {
        return jsonResponse({ detail: "nope" }, opts.workspaceToolsStatus)
      }
      if (opts.workspaceTools && url.includes("/playground/tools")) {
        return jsonResponse(opts.workspaceTools)
      }
      if (url.includes(`${API_ROOT}/tools`)) {
        if (opts.toolsStatus && opts.toolsStatus >= 400) {
          return jsonResponse({ detail: "nope" }, opts.toolsStatus)
        }
        return jsonResponse(opts.tools ?? TOOLS)
      }
      if (url.includes("/tool-settings/") && url.endsWith("/test")) {
        return jsonResponse(
          opts.testBody ?? { ok: true, reason: "reachable (HTTP 200)" },
        )
      }
      if (url.includes(`${API_ROOT}/tool-settings`)) {
        if (method === "PATCH") {
          if (opts.patchStatus && opts.patchStatus >= 400) {
            return jsonResponse(
              { detail: opts.patchDetail ?? "bad" },
              opts.patchStatus,
            )
          }
          const body = JSON.parse(String(init?.body)) as Record<string, unknown>
          current = {
            fields: current.fields.map((f) =>
              f.key in body
                ? { ...f, value: body[f.key] as ToolSettingField["value"] }
                : f,
            ),
          }
        }
        return jsonResponse(current)
      }
      return jsonResponse([])
    })
}

// The label a control now carries: the visible label and the config key beside
// it, which is what makes "Backend URL" unique on a page configuring three
// services.
const named = (label: string, key: string) => `${label} ${key}`
const SESSION_IMAGE = named("Session image", "sandbox_session_image")
const SANDBOX_URL = named("Sandbox URL", "sandbox_url")
const EXECUTOR = named(
  "Who runs provider code tools",
  "code_execution_executor",
)
const GUARDRAILS_URL = named("Backend URL", "guardrails_url")

/** The last PATCH body the page sent, parsed. */
function lastPatch(fetchMock: ReturnType<typeof mockApi>) {
  const call = fetchMock.mock.calls
    .filter(([, init]) => (init?.method ?? "") === "PATCH")
    .at(-1)
  return call ? (JSON.parse(String(call[1]?.body)) as unknown) : undefined
}

describe("ToolsGuardrailsPage", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("points the organization's guardrails at their own page", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)

    expect(
      await screen.findByRole("link", { name: "Guardrails" }),
    ).toHaveAttribute("href", "/organization/guardrails")
  })

  it("renders a service's group and effective values", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)

    expect(
      await screen.findByRole("heading", { name: "Backend" }),
    ).toBeInTheDocument()
    expect(screen.getByLabelText(GUARDRAILS_URL)).toHaveValue(
      "http://guardrails:8000",
    )
    // Another service's group is not on this view.
    expect(
      screen.queryByRole("heading", { name: "Sandbox" }),
    ).not.toBeInTheDocument()
  })

  it("holds the tool's row and its group in place until their reads answer", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse(organizationContext())
      }
      if (
        url.endsWith(`${API_ROOT}/tools`) ||
        url.includes(`${API_ROOT}/tool-settings`)
      ) {
        return new Promise<Response>(() => {})
      }
      return jsonResponse([])
    })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    // Named before the tool list answers, so the card does not grow when it does.
    expect(await screen.findByText("otari_code_execution")).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Sandbox" })).toBeInTheDocument()
    expect(screen.queryByLabelText(SANDBOX_URL)).not.toBeInTheDocument()
  })

  it("renders the sandbox group on its own view", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(
      await screen.findByRole("heading", { name: "Sandbox" }),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(GUARDRAILS_URL)).not.toBeInTheDocument()
    // Web search's settings are on the deployment's Web search page.
    expect(
      screen.queryByRole("heading", { name: /Search backend/ }),
    ).not.toBeInTheDocument()
  })

  it("leaves the page column to the shell rather than capping its own", async () => {
    mockApi()
    const { container } = await renderWithClient(
      <ToolsGuardrailsPage only="sandbox" />,
    )
    await screen.findByLabelText(SANDBOX_URL)

    expect(container.firstElementChild?.className).not.toMatch(/\bmax-w-/)
  })

  it("saves a URL change on blur, with no Save button on the page", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)
    await screen.findByLabelText(GUARDRAILS_URL)

    const input = screen.getByLabelText(GUARDRAILS_URL)
    await user.clear(input)
    await user.type(input, "http://guardrails:9000")
    await user.tab()

    await waitFor(() =>
      expect(lastPatch(fetchMock)).toEqual({
        guardrails_url: "http://guardrails:9000",
      }),
    )
    expect(screen.queryByRole("button", { name: /^Save/ })).toBeNull()
  })

  it("commits a field on Enter without leaving it by hand", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    await screen.findByLabelText(SANDBOX_URL)
    await user.click(screen.getByRole("button", { name: "Advanced" }))

    await user.type(screen.getByLabelText(SESSION_IMAGE), "py:3.13{Enter}")

    await waitFor(() =>
      expect(lastPatch(fetchMock)).toEqual({
        sandbox_session_image: "py:3.13",
      }),
    )
  })

  it("does not save a field that was focused and left unchanged", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)
    await screen.findByLabelText(GUARDRAILS_URL)

    await user.click(screen.getByLabelText(GUARDRAILS_URL))
    await user.tab()

    expect(lastPatch(fetchMock)).toBeUndefined()
  })

  it("clears a URL to null when emptied", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)
    await screen.findByLabelText(GUARDRAILS_URL)

    await user.clear(screen.getByLabelText(GUARDRAILS_URL))
    await user.tab()

    await waitFor(() =>
      expect(lastPatch(fetchMock)).toEqual({ guardrails_url: null }),
    )
  })

  it("trims surrounding whitespace when saving a text field", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    await screen.findByLabelText(SANDBOX_URL)
    await user.click(screen.getByRole("button", { name: "Advanced" }))

    await user.type(screen.getByLabelText(SESSION_IMAGE), "  py:3.13  ")
    await user.tab()

    await waitFor(() =>
      expect(lastPatch(fetchMock)).toEqual({
        sandbox_session_image: "py:3.13",
      }),
    )
  })

  it.each([
    ["web_search", "/admin/web-search", "Web search"],
    ["sandbox", "/admin/code-execution", "Code execution pricing"],
  ] as const)(
    "sends an operator on %s to the deployment's own page rather than pricing here",
    async (only, href, name) => {
      const fetchMock = mockApi()
      await renderWithClient(<ToolsGuardrailsPage only={only} />)

      expect(await screen.findByRole("link", { name })).toHaveAttribute(
        "href",
        href,
      )
      // One editor per rate, and it is the deployment's page.
      expect(
        fetchMock.mock.calls.some(([url]) =>
          String(url).includes(`${API_ROOT}/pricing`),
        ),
      ).toBe(false)
    },
  )

  it("tests a URL for reachability and announces the result", async () => {
    mockApi({ testBody: { ok: true, reason: "reachable (HTTP 200)" } })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)
    await screen.findByLabelText(GUARDRAILS_URL)

    await user.click(screen.getByRole("button", { name: "Test guardrails" }))
    expect(await screen.findByText("reachable (HTTP 200)")).toBeInTheDocument()
  })

  it("does not keep a test result against a URL that changed underneath it", async () => {
    // Editing the field already drops a stale result (the onChange reset). This
    // covers the path that reset does not: the committed URL changing from a
    // refetch re-seeds the input with no keystroke, so a result must be gated on
    // the URL it tested.
    const user = userEvent.setup()
    let guardrailsUrl = "http://guardrails:8000"
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse(organizationContext())
      }
      if (url.includes("/tool-settings/") && url.endsWith("/test")) {
        return jsonResponse({ ok: true, reason: "reachable (HTTP 200)" })
      }
      if (url.includes(`${API_ROOT}/tool-settings`)) {
        return jsonResponse({
          fields: FIELDS.map((f) =>
            f.key === "guardrails_url" ? { ...f, value: guardrailsUrl } : f,
          ),
        })
      }
      return jsonResponse([])
    })
    const { client } = await renderWithClient(
      <ToolsGuardrailsPage only="guardrails" />,
    )
    await screen.findByLabelText(GUARDRAILS_URL)

    await user.click(screen.getByRole("button", { name: "Test guardrails" }))
    expect(await screen.findByText("reachable (HTTP 200)")).toBeInTheDocument()

    // A refetch brings a different URL, as another tab's save would.
    guardrailsUrl = "http://guardrails:9999"
    await act(() => client.invalidateQueries())

    await waitFor(() =>
      expect(screen.getByLabelText(GUARDRAILS_URL)).toHaveValue(
        "http://guardrails:9999",
      ),
    )
    expect(screen.queryByText("reachable (HTTP 200)")).not.toBeInTheDocument()
  })

  it("shows a rejected save in the row it came from, keeping the typed value", async () => {
    mockApi({
      patchStatus: 422,
      patchDetail: "URL must use http or https, got no scheme.",
    })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    await screen.findByLabelText(SANDBOX_URL)

    const input = screen.getByLabelText(SANDBOX_URL)
    await user.type(input, "ftp://bad")
    await user.tab()

    expect(
      await screen.findByText(/must use http or https/),
    ).toBeInTheDocument()
    expect(input).toHaveValue("ftp://bad")
    expect(input).toHaveAttribute("aria-invalid", "true")
  })

  it("offers a closed-vocabulary setting as a select and saves the chosen value", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    await screen.findByLabelText(SANDBOX_URL)
    await user.click(screen.getByRole("button", { name: "Advanced" }))

    expect(selectTrigger(EXECUTOR)).toHaveTextContent("Default (auto)")
    // No sandbox URL in the fixture, so the row says the setting is inert.
    expect(
      screen.getByText(/Takes effect once a sandbox is configured/),
    ).toBeInTheDocument()
    await pickOption(user, EXECUTOR, "Always here, on this sandbox")

    await waitFor(() =>
      expect(lastPatch(fetchMock)).toEqual({
        code_execution_executor: "otari",
      }),
    )
  })

  it("says a hosted provider is ready once a key is stored", async () => {
    mockApi({
      settings: {
        ...RESPONSE,
        sandbox_provider: "boxd",
        sandbox_credential: {
          source: "stored",
          last4: "abcd",
          env_var: "BOXD_API_KEY",
        },
      },
    })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(await screen.findByText("boxd")).toBeInTheDocument()
    expect(screen.queryByText(/needs a key/)).not.toBeInTheDocument()
  })

  it("names a self-hosted sandbox and leaves the purpose hint to the API", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    await screen.findByLabelText(SANDBOX_URL)

    expect(screen.getByText("Self-hosted")).toBeInTheDocument()
    expect(screen.queryByText("sandbox_purpose_hint")).not.toBeInTheDocument()
  })

  it("names E2B, says it needs a key, and hides only the sandbox URL", async () => {
    mockApi({ settings: { ...RESPONSE, sandbox_provider: "e2b" } })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    // The fixture stores no credential, so leases would be refused.
    expect(await screen.findByText("E2B · needs a key")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Advanced" }))
    expect(screen.queryByLabelText(SANDBOX_URL)).not.toBeInTheDocument()
    expect(screen.queryByLabelText(SESSION_IMAGE)).not.toBeInTheDocument()
    // E2B is a sandbox, so the executor is not inert.
    expect(selectTrigger(EXECUTOR)).toBeInTheDocument()
    expect(
      screen.queryByText(/Takes effect once a sandbox is configured/),
    ).not.toBeInTheDocument()
  })

  it("names boxd, drops the sandbox URL and keeps the snapshot field editable", async () => {
    mockApi({ settings: { ...RESPONSE, sandbox_provider: "boxd" } })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(await screen.findByText("boxd · needs a key")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Advanced" }))
    expect(screen.queryByLabelText(SANDBOX_URL)).not.toBeInTheDocument()
    expect(screen.getByLabelText(SESSION_IMAGE)).toBeEnabled()
    // The same setting means a snapshot here, so the Docker example is gone.
    expect(screen.getByLabelText(SESSION_IMAGE)).toHaveAttribute(
      "placeholder",
      "my-snapshot",
    )
    expect(selectTrigger(EXECUTOR)).toBeInTheDocument()
    expect(
      screen.queryByText(/Takes effect once a sandbox is configured/),
    ).not.toBeInTheDocument()
  })

  it("renders a backend field no group lists (fallback)", async () => {
    // A field the backend reports for a service that no group in SERVICES names
    // must still render, so a backend addition is not hidden.
    const withExtra: ToolSettingsResponse = {
      fields: [
        ...FIELDS,
        {
          key: "sandbox_timeout_s",
          service: "sandbox",
          type: "int",
          value: 30,
          description: "New knob.",
        },
      ],
    }
    mockApi({ settings: withExtra })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(
      await screen.findByLabelText("sandbox_timeout_s"),
    ).toBeInTheDocument()
  })

  it.each([
    ["sandbox", SANDBOX_URL],
    ["guardrails", GUARDRAILS_URL],
  ] as const)(
    "lays every %s row out with the label left and the control in a shared lane",
    async (only, label) => {
      // One row shape for every field type, which is what keeps the controls in a
      // column down a group whether or not a row also carries a Test button.
      mockApi()
      await renderWithClient(<ToolsGuardrailsPage only={only} />)
      await screen.findByLabelText(label)

      const field = screen.getByLabelText(label)
      // No field carries a width of its own: the lane owns the width, and a
      // second one at the call site is how the column got a different left
      // edge on every row.
      expect(field.className).not.toMatch(/\b(md|lg):w-\[/)
      expect(field.closest(`div[class*="${CONTROL_LANE}"]`)).not.toBeNull()
    },
  )
})

describe("ToolsGuardrailsPage tool status", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("heads each tool's settings with whether the deployment can run it", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    expect(
      await screen.findByRole("button", { name: /otari_web_search/ }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /otari_web_fetch/ }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /otari_code_execution/ }),
    ).not.toBeInTheDocument()
  })

  it("heads the sandbox's settings with the code-execution tool and why it is off", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(
      await screen.findByRole("button", { name: /otari_code_execution/ }),
    ).toBeInTheDocument()
    // The code-execution fixture has available: false.
    expect(
      screen.getByRole("button", { name: /Unavailable · no sandbox/ }),
    ).toBeInTheDocument()
  })

  it("heads the guardrails service with no tool row, since it declares none", async () => {
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="guardrails" />)

    await screen.findByLabelText(GUARDRAILS_URL)
    expect(
      screen.queryByRole("button", { name: /otari_/ }),
    ).not.toBeInTheDocument()
  })

  it("opens to the type a client declares and the reason a tool is unavailable", async () => {
    mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    const row = await screen.findByRole("button", {
      name: /otari_code_execution/,
    })
    expect(row).toHaveAttribute("aria-expanded", "false")
    await user.click(row)

    expect(row).toHaveAttribute("aria-expanded", "true")
    // Two rows in the page's own grammar, not a pair of eyebrowed paragraphs.
    expect(screen.getByText("Why unavailable")).toBeInTheDocument()
    expect(screen.getByText("Declare in a request")).toBeInTheDocument()
    // The value is selectable text beside a copy button, sized to its content:
    // the Clipboard API is absent on plain-HTTP origins, so the manual path is
    // the one that always works.
    expect(
      screen.getByText('"type": "otari_code_execution"'),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", {
        name: "Copy tools[].type for otari_code_execution",
      }),
    ).toBeInTheDocument()
  })

  it("names the provider keywords interception adds", async () => {
    mockApi({
      tools: {
        object: "list",
        data: [
          {
            ...TOOLS.data[0],
            accepted_types: [
              "otari_web_search",
              "web_search",
              "web_search_<date>",
            ],
          },
        ],
      },
    })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    await user.click(
      await screen.findByRole("button", { name: /otari_web_search/ }),
    )
    expect(
      screen.getByText("web_search, web_search_<date>"),
    ).toBeInTheDocument()
  })

  it("sends an unconfigured sandbox to its own backend field", async () => {
    // The shortcut is the only thing on the page that moves an operator from
    // "why is this off" to the field that turns it on, and it is keyed off the
    // service's url-typed field, not off which tool is being rendered.
    mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    await user.click(
      await screen.findByRole("button", { name: /otari_code_execution/ }),
    )

    await user.click(screen.getByRole("button", { name: "Set backend URL ↓" }))
    expect(screen.getByLabelText(SANDBOX_URL)).toHaveFocus()
  })

  it("says Fetch is disabled rather than sending it to a URL field", async () => {
    // Fetch has no backend of its own: web_fetch_enabled is startup-only, so
    // the default "set a backend URL" reason would name a field that cannot
    // turn it on.
    mockApi({
      tools: {
        object: "list",
        data: TOOLS.data.map((tool) =>
          tool.id === "otari_web_fetch" ? { ...tool, available: false } : tool,
        ),
      },
    })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    const row = await screen.findByRole("button", {
      name: /otari_web_fetch/,
    })
    expect(row).toHaveTextContent("Unavailable · not enabled")
    await user.click(row)

    expect(
      screen.getByText(/Set OTARI_WEB_FETCH_ENABLED=true/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Set backend URL ↓" }),
    ).not.toBeInTheDocument()
  })

  it("opens the Fetch declaration a client must send", async () => {
    mockApi()
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    await user.click(
      await screen.findByRole("button", { name: /otari_web_fetch/ }),
    )

    expect(screen.getByText('"type": "otari_web_fetch"')).toBeInTheDocument()
    // Fetch's own docs heading, not the Web search one its card sits under.
    expect(
      screen.getByRole("link", { name: /Developer docs/ }),
    ).toHaveAttribute("href", expect.stringContaining("tools.md#web-fetch"))
  })

  it("locks the workspace switch when neither web tool can run here", async () => {
    mockApi({
      tools: {
        object: "list",
        data: TOOLS.data.map((tool) => ({ ...tool, available: false })),
      },
      context: organizationContext({
        workspace_memberships: [
          {
            workspace_id: "11111111-1111-1111-1111-111111111111",
            name: "Alpha",
            role: "admin",
          },
        ],
      }),
    })
    await renderWithClient(
      <SelectedWorkspaceProvider>
        <ToolsGuardrailsPage only="web_search" />
      </SelectedWorkspaceProvider>,
    )

    expect(
      await screen.findByText(/Neither tool can run on this deployment/),
    ).toBeInTheDocument()
  })

  it("says each web tool is off in a workspace whose requests may not declare it", async () => {
    const user = userEvent.setup()
    mockApi({
      context: organizationContext({
        workspace_memberships: [
          {
            workspace_id: "11111111-1111-1111-1111-111111111111",
            name: "Alpha",
            role: "admin",
          },
        ],
      }),
      workspaceTools: workspaceTools({
        web_search: {
          configured: true,
          enabled: false,
          reason: "Turned off for this workspace.",
        },
        web_fetch: { configured: true, enabled: true, reason: null },
      }),
    })
    await renderWithClient(
      <SelectedWorkspaceProvider>
        <ToolsGuardrailsPage only="web_search" />
      </SelectedWorkspaceProvider>,
    )

    expect(await screen.findByText("Off in Alpha")).toBeInTheDocument()
    expect(screen.getByText("Available")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: /otari_web_search/ }))
    expect(screen.getByText("Why off in Alpha")).toBeInTheDocument()
    expect(
      screen.getByText("Turned off for this workspace."),
    ).toBeInTheDocument()
  })

  it("does not call a search unavailable where the workspace's organization key serves it", async () => {
    // The deployment's own answer is read without a key, so it cannot see a
    // search key the workspace's organization holds.
    mockApi({
      context: organizationContext({
        workspace_memberships: [
          {
            workspace_id: "11111111-1111-1111-1111-111111111111",
            name: "Alpha",
            role: "admin",
          },
        ],
      }),
      tools: {
        object: "list",
        data: TOOLS.data.map((tool) =>
          tool.id === "otari_web_search" ? { ...tool, available: false } : tool,
        ),
      },
      workspaceTools: workspaceTools(),
    })
    await renderWithClient(
      <SelectedWorkspaceProvider>
        <ToolsGuardrailsPage only="web_search" />
      </SelectedWorkspaceProvider>,
    )

    const row = await screen.findByRole("button", {
      name: /otari_web_search.*Available$/,
    })
    await userEvent.setup().click(row)
    expect(screen.queryByText("Why unavailable")).toBeNull()
  })

  it("leaves a refused switch's error behind when the workspace changes", async () => {
    const [ALPHA, BETA] = [
      "11111111-1111-1111-1111-111111111111",
      "22222222-2222-2222-2222-222222222222",
    ]
    const spy = mockApi({
      context: organizationContext({
        workspace_memberships: [
          { workspace_id: ALPHA, name: "Alpha", role: "admin" },
          { workspace_id: BETA, name: "Beta", role: "admin" },
        ],
      }),
    })
    const previous = spy.getMockImplementation()
    spy.mockImplementation(async (input, init) => {
      if (!/\/web-search$/.test(String(input))) {
        return (await previous?.(input, init)) as Response
      }
      return init?.method === "PUT"
        ? jsonResponse({ detail: "Refused in Alpha." }, 409)
        : jsonResponse(workspaceWebSearchConfig())
    })
    function SwitchToBeta() {
      const { select } = useSelectedWorkspace()
      return (
        <button type="button" onClick={() => select(BETA)}>
          Go to Beta
        </button>
      )
    }
    const user = userEvent.setup()
    await renderWithClient(
      <SelectedWorkspaceProvider>
        <SwitchToBeta />
        <ToolsGuardrailsPage only="web_search" />
      </SelectedWorkspaceProvider>,
    )
    expect(await screen.findByText("Allow in Alpha")).toBeInTheDocument()
    const access = screen.getByRole("switch", { name: "Allow web access" })
    await waitFor(() => expect(access).toBeEnabled())
    await user.click(access)
    expect(await screen.findByText("Refused in Alpha.")).toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Go to Beta" }))
    expect(await screen.findByText("Allow in Beta")).toBeInTheDocument()
    expect(screen.queryByText("Refused in Alpha.")).not.toBeInTheDocument()
  })

  it("claims nothing for a workspace whose answer could not be read", async () => {
    mockApi({
      workspaceToolsStatus: 500,
      context: organizationContext({
        workspace_memberships: [
          {
            workspace_id: "11111111-1111-1111-1111-111111111111",
            name: "Alpha",
            role: "admin",
          },
        ],
      }),
    })
    await renderWithClient(
      <SelectedWorkspaceProvider>
        <ToolsGuardrailsPage only="web_search" />
      </SelectedWorkspaceProvider>,
    )

    expect(await screen.findAllByText("Could not read")).toHaveLength(2)
    expect(screen.queryByText("Available")).not.toBeInTheDocument()
  })

  it("keeps the editable settings usable when /api/v1/tools fails", async () => {
    // The status row is reference material; a failed discovery fetch must not
    // take the settings form down with it.
    mockApi({ toolsStatus: 500 })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(await screen.findByLabelText(SANDBOX_URL)).toBeInTheDocument()
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: /otari_code_execution/ }),
      ).not.toBeInTheDocument(),
    )
  })

  it("sends an operator with no search tool to the deployment's Web search page", async () => {
    mockApi({
      tools: {
        object: "list",
        data: TOOLS.data.map((tool) =>
          tool.id === "otari_web_search" ? { ...tool, available: false } : tool,
        ),
      },
    })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    const row = await screen.findByRole("button", {
      name: /otari_web_search/,
    })
    expect(row).toHaveTextContent("Unavailable · no search tool")
    await user.click(row)

    expect(
      screen.getByRole("link", { name: "Set up search tools →" }),
    ).toHaveAttribute("href", "/admin/web-search")
  })

  it("carries no MCP servers section on any service view", async () => {
    // The MCP servers have a tab of their own; none of these views owns them.
    mockApi()
    for (const only of ["web_search", "sandbox", "guardrails"] as const) {
      const { unmount } = await renderWithClient(
        <ToolsGuardrailsPage only={only} />,
      )
      await screen.findAllByText(/Setup|Backend|Sandbox|otari_|Web search/)
      expect(
        screen.queryByRole("heading", { name: "MCP servers" }),
      ).not.toBeInTheDocument()
      unmount()
    }
  })
})

describe("ToolsGuardrailsPage by caller role", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("shows a non-operator the workspace cards and the still-operator-only reads are not fired", async () => {
    const fetchMock = mockApi({
      settings: TENANT_RESPONSE,
      context: organizationContext({
        deployment_operator: false,
        role: "member",
      }),
    })
    // The workspace cards, in the state a harness with no selected workspace
    // lands in; their real forms are covered by their own suites.
    const { unmount } = await renderWithClient(
      <ToolsGuardrailsPage only="web_search" />,
    )
    expect(
      await screen.findByText(/Per-workspace web access is set on a workspace/),
    ).toBeInTheDocument()
    unmount()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)
    expect(
      await screen.findByText(
        /Per-workspace code execution is set on a workspace/,
      ),
    ).toBeInTheDocument()

    // No deployment search-tools group, whose read is still operator-only.
    expect(
      screen.queryByRole("heading", { name: "Search tools" }),
    ).not.toBeInTheDocument()
    const urls = fetchMock.mock.calls.map(([input]) => String(input))
    expect(urls.some((url) => url.includes(`${API_ROOT}/search-tools`))).toBe(
      false,
    )
  })

  it("shows a non-operator none of the deployment's web-search settings", async () => {
    mockApi({
      settings: TENANT_RESPONSE,
      context: organizationContext({
        deployment_operator: false,
        role: "member",
      }),
    })
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    // The tools and the workspace answer are what a member acts on; the
    // backend, its tuning and its per-call rate are the operator's.
    expect(
      await screen.findByRole("button", { name: /otari_web_search/ }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("heading", { name: "Search backend" }),
    ).not.toBeInTheDocument()
    expect(screen.queryByText("web_search_max_results")).not.toBeInTheDocument()
    expect(screen.queryByText("Price per call")).not.toBeInTheDocument()
    expect(screen.queryByText("Search and fetch tools")).not.toBeInTheDocument()
  })

  it("keeps a narrowed service page working for a non-operator", async () => {
    // The sidebar's per-service children render this page with `only`, so the
    // member-appropriate card has to survive the narrowing too.
    mockApi({
      context: organizationContext({
        deployment_operator: false,
        role: "member",
      }),
    })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    expect(
      await screen.findByText(
        /Per-workspace code execution is set on a workspace/,
      ),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(SANDBOX_URL)).not.toBeInTheDocument()
  })

  it("shows a non-operator the tool, and only that it is off when it is", async () => {
    mockApi({
      settings: TENANT_RESPONSE,
      context: organizationContext({
        deployment_operator: false,
        role: "member",
      }),
    })
    const user = userEvent.setup()
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    // The fixture's sandbox is unconfigured, so the tool reads as unavailable.
    const card = await screen.findByRole("button", {
      name: /otari_code_execution/,
    })
    expect(card).toHaveTextContent("Unavailable")
    expect(card).not.toHaveTextContent("no backend")
    await user.click(card)
    expect(
      screen.getByText("Not available on this deployment."),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /Set backend URL/ }),
    ).not.toBeInTheDocument()
  })

  it("shows a non-operator no deployment sandbox settings at all", async () => {
    mockApi({
      settings: TENANT_RESPONSE,
      context: organizationContext({
        deployment_operator: false,
        role: "member",
      }),
    })
    await renderWithClient(<ToolsGuardrailsPage only="sandbox" />)

    await screen.findByText(
      /Per-workspace code execution is set on a workspace/,
    )
    expect(
      screen.queryByRole("heading", { name: "Sandbox" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByText("code_execution_executor"),
    ).not.toBeInTheDocument()
  })

  it("still renders the operator forms alongside the workspace cards for an operator", async () => {
    // The operator is a member too: gating the deployment-wide reads must not
    // have cost them either half of the page.
    mockApi()
    await renderWithClient(<ToolsGuardrailsPage only="web_search" />)

    expect(
      await screen.findByRole("link", { name: "Web search" }),
    ).toHaveAttribute("href", "/admin/web-search")
    expect(
      screen.getByText(/Per-workspace web access is set on a workspace/),
    ).toBeInTheDocument()
  })
})
