import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useRouter } from "@tanstack/react-router"
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ComponentProps, ReactElement, ReactNode } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  CatalogFacets,
  CatalogModelDetail,
  CatalogModelSummary,
  CatalogOffering,
  CatalogResponse,
  OrganizationContext,
} from "@/client"
import { ModelCatalogPage } from "@/features/models/ModelCatalogPage"
import { ModelDetailPage } from "@/features/models/ModelDetailPage"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

// DataTable caches each rendered row on its `columns`, so what the page hands
// it must keep its identity while nothing about the columns changes.
const columnsSeen: unknown[] = []
vi.mock("@/design-system/data/DataTable", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/design-system/data/DataTable")>()
  return {
    ...actual,
    DataTable: ((props: ComponentProps<typeof actual.DataTable>) => {
      columnsSeen.push(props.columns)
      return actual.DataTable(props)
    }) as typeof actual.DataTable,
  }
})

const CAPABILITIES = {
  reasoning: true,
  tool_call: true,
  structured_output: false,
  attachment: false,
  temperature: true,
}

const GLM: CatalogModelSummary = {
  id: "z-ai/glm-5.3",
  name: "GLM-5.3",
  vendor: "Z.ai",
  description: "Z.ai's flagship.",
  family: "glm",
  capabilities: CAPABILITIES,
  input_modalities: ["text"],
  output_modalities: ["text"],
  context_window: 200_000,
  max_output_tokens: 128_000,
  release_date: "2026-07-01",
  knowledge_cutoff: null,
  open_weights: true,
  deprecated: false,
  offering_count: 2,
  provider_count: 2,
  providers: ["fireworks", "nebius"],
  selector: "z-ai/glm-5.3",
  resolves_to: "nebius:zai-org/GLM-5.3",
  selectors: [
    "fireworks:accounts/fireworks/models/glm-5p3",
    "nebius:zai-org/GLM-5.3",
  ],
  price_sources: ["defaults", "deployment"],
  unpriced_count: 0,
  discovered: true,
  price_unit: "token",
  min_input_price_per_million: 0.5,
  min_output_price_per_million: 2,
}

const KIMI: CatalogModelSummary = {
  ...GLM,
  id: "moonshotai/kimi-k2.6",
  name: "Kimi K2.6",
  vendor: "Moonshot AI",
  description: null,
  family: null,
  capabilities: { ...CAPABILITIES, reasoning: false },
  context_window: 262_144,
  open_weights: false,
  offering_count: 1,
  provider_count: 1,
  providers: ["nebius"],
  selector: null,
  resolves_to: null,
  selectors: ["nebius:moonshotai/Kimi-K2.6"],
  price_sources: ["defaults"],
  unpriced_count: 0,
  discovered: true,
  price_unit: "token",
  min_input_price_per_million: 0.6,
  min_output_price_per_million: 2.4,
}

function offering(overrides: Partial<CatalogOffering>): CatalogOffering {
  return {
    selector: "nebius:zai-org/GLM-5.3",
    short_selector: "nebius:z-ai/glm-5.3",
    provider: "nebius",
    provider_type: "nebius",
    credential: "deployment",
    metadata_override_owner: "deployment",
    discovered: true,
    provider_filtered: false,
    zero_data_retention: false,
    context_window: 200_000,
    max_output_tokens: 128_000,
    quantization: null,
    pricing: {
      input_price_per_million: 0.5,
      output_price_per_million: 2,
      cache_read_price_per_million: 0.05,
      cache_write_price_per_million: null,
      pricing_tiers: [],
      unit: "token",
    },
    price_source: "deployment",
    price_reference: "nebius:zai-org/GLM-5.3",
    ...overrides,
  }
}

const GLM_DETAIL: CatalogModelDetail = {
  ...GLM,
  default_pricing: true,
  offerings: [
    offering({}),
    offering({
      selector: "fireworks:accounts/fireworks/models/glm-5p3",
      short_selector: "fireworks:z-ai/glm-5.3",
      provider: "fireworks",
      provider_type: "fireworks",
      context_window: 131_072,
      max_output_tokens: 16_384,
      pricing: {
        input_price_per_million: 0.075,
        output_price_per_million: 2.5,
        cache_read_price_per_million: null,
        cache_write_price_per_million: null,
        pricing_tiers: [],
        unit: "token",
      },
      price_source: "defaults",
      price_reference: "fireworks:glm-5p3",
    }),
  ],
  hidden_by_provider_filters: false,
  also_available_from: [{ provider_type: "groq", name: "Groq" }],
}

const CATALOG: CatalogResponse = {
  default_pricing: true,
  defaults_as_of: null,
  metadata_available: true,
  hidden_by_provider_filters: 0,
  count: 2,
  models: [GLM, KIMI],
  facets: {
    total_count: 2,
    providers: ["fireworks", "nebius"],
    vendors: [
      { value: "Z.ai", vendor_slug: "z-ai" },
      { value: "Moonshot AI", vendor_slug: "moonshot-ai" },
    ],
    types: ["chat"],
  },
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(
  options: {
    catalog?: CatalogResponse
    context?: OrganizationContext
    list?: (
      params: URLSearchParams,
    ) => CatalogResponse | Response | Promise<CatalogResponse | Response>
    /** The organization's provider and model maker filter lists. */
    workspaceFilters?: Record<string, unknown>
    filters?: Record<string, unknown>
    /** What the filter preview lists, which is where the banner's names come from. */
    preview?: Record<string, unknown>
  } = {},
) {
  const catalog = options.catalog ?? CATALOG
  const context = options.context ?? organizationContext()
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
      return jsonResponse(GLM_DETAIL)
    }
    if (url.includes(`${API_ROOT}/catalog/models/`)) {
      return jsonResponse({ detail: "Model 'nope' not found" }, 404)
    }
    if (url.includes(`${API_ROOT}/catalog/models`)) {
      const params = new URL(url, "http://localhost").searchParams
      if (options.list) {
        const response = await options.list(params)
        return response instanceof Response ? response : jsonResponse(response)
      }
      // Fixture responses emulate only the requests exercised by these UI tests.
      // Selection semantics are covered by the backend's query tests.
      let models = catalog.models
      if (
        params.get("provider") === "fireworks" ||
        params.get("capability") === "reasoning"
      )
        models = [GLM]
      if (
        params.get("search") === "moonshot" ||
        params.get("output_modality") === "image" ||
        params.get("type") === "image"
      )
        models = [KIMI]
      return jsonResponse({
        ...catalog,
        count: models === catalog.models ? catalog.count : models.length,
        models,
      })
    }
    if (url.includes(`${API_ROOT}/catalog/provider-filters/preview`))
      return jsonResponse(
        options.preview ?? {
          kept_models: 0,
          total_models: 0,
          providers: [],
          vendors: [],
        },
      )
    if (/\/workspaces\/[^/]+\/provider-filters/.test(url))
      return jsonResponse(options.workspaceFilters ?? {})
    if (url.includes("/organizations/me/provider-filters"))
      return jsonResponse({
        allowed_providers: null,
        blocked_providers: [],
        allowed_vendors: null,
        blocked_vendors: [],
        ...options.filters,
      })
    if (url.includes(`${API_ROOT}/organizations/me`))
      return jsonResponse(context)
    return jsonResponse([])
  })
}

function renderPage(ui: ReactElement, url = "/models") {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    </DeploymentProvider>,
    {
      wrapper: withRouter({
        url,
        routes: [
          {
            path: "/models/$vendor/$model",
            element: <span>opened a model</span>,
          },
        ],
      }),
    },
  )
}

// The catalog with a real model page behind its cards. The providers sit
// outside the router here, unlike `renderPage`, so the model page has them too.
// The page carries a probe for the browser's Back, which the test router's
// memory history otherwise has no control for.
function renderWithModelPage(url = "/models") {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const Router = withRouter({
    url,
    routes: [
      {
        path: "/models/$vendor/$model",
        element: (
          <>
            <ModelDetailPage modelId="z-ai/glm-5.3" />
            <BrowserBack />
          </>
        ),
      },
    ],
  })
  return render(<ModelCatalogPage />, {
    wrapper: ({ children }: { children: ReactNode }) => (
      <DeploymentProvider value={bootstrap()}>
        <QueryClientProvider client={client}>
          <Router>{children}</Router>
        </QueryClientProvider>
      </DeploymentProvider>
    ),
  })
}

function BrowserBack() {
  const router = useRouter()
  return (
    <button type="button" onClick={() => router.history.back()}>
      Browser back
    </button>
  )
}

/** The query of the first catalog list request, the one the URL alone set. */
function firstListRequest(fetchMock: ReturnType<typeof mockApi>) {
  const url = fetchMock.mock.calls
    .map(([input]) => String(input))
    .find((call) => call.includes(`${API_ROOT}/catalog/models?`))
  return new URL(String(url), "http://localhost").searchParams
}

describe("ModelCatalogPage", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    localStorage.clear()
  })

  it("lists what the selected workspace may call", async () => {
    const workspaceId = "44444444-4444-4444-4444-444444444444"
    const fetchMock = mockApi({
      context: organizationContext({
        workspace_memberships: [
          { workspace_id: workspaceId, name: "Research", role: "owner" },
        ],
      }),
    })
    renderPage(
      <SelectedWorkspaceProvider>
        <ModelCatalogPage />
      </SelectedWorkspaceProvider>,
    )

    await screen.findByRole("list", { name: "Models" })
    const requests = fetchMock.mock.calls
      .map(([input]) => String(input))
      .filter((call) => call.includes(`${API_ROOT}/catalog/models?`))
    // Every list read names it, the first included: the page waits for the
    // selection rather than showing the whole organization first.
    expect(requests.length).toBeGreaterThan(0)
    for (const request of requests) {
      expect(
        new URL(request, "http://localhost").searchParams.get("workspace_id"),
      ).toBe(workspaceId)
    }
  })

  it("lists one card per model with the cheapest offering's price and a link to its page", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)

    const list = await screen.findByRole("list", { name: "Models" })
    const glm = within(list).getByRole("link", { name: "Z.ai: GLM-5.3" })
    expect(glm).toHaveAttribute("href", "/models/z-ai/glm-5.3")
    const card = glm.closest("article") as HTMLElement
    // Two providers folded into one card, priced from the cheaper.
    expect(within(card).getByText("2 providers")).toBeInTheDocument()
    expect(within(card).getByText("$0.50/M input tokens")).toBeInTheDocument()
    expect(within(card).getByText("$2.00/M output tokens")).toBeInTheDocument()
    expect(within(card).getByText("200K context")).toBeInTheDocument()
    expect(within(card).getByText("Z.ai's flagship.")).toBeInTheDocument()
  })

  it("names a price in the unit it bills, and no number for mixed units", async () => {
    mockApi({
      catalog: {
        ...CATALOG,
        models: [
          {
            ...KIMI,
            price_unit: "image",
            min_input_price_per_million: 40_000,
            min_output_price_per_million: 0,
          },
          {
            ...GLM,
            price_unit: null,
            min_input_price_per_million: null,
            min_output_price_per_million: null,
          },
        ],
      },
    })
    renderPage(<ModelCatalogPage />)

    const list = await screen.findByRole("list", { name: "Models" })
    const kimi = within(list)
      .getByRole("link", { name: /Kimi K2.6/ })
      .closest("article") as HTMLElement
    expect(within(kimi).getByText("$0.04 per image")).toBeInTheDocument()
    expect(within(kimi).queryByText(/tokens/)).toBeNull()
    const glm = within(list)
      .getByRole("link", { name: "Z.ai: GLM-5.3" })
      .closest("article") as HTMLElement
    expect(within(glm).getByText("priced in several units")).toBeInTheDocument()
  })

  it("marks the maker on a card and in the table", async () => {
    // The wiring, not the resolution: `brandMarks` pins which glyph a slug
    // gets, and this pins that the page asks. Z.ai has a mark, so a card's
    // meta line carries an <svg> beside "by Z.ai" and so does the table's
    // sub-line under the same model.
    mockApi()
    renderPage(<ModelCatalogPage />)

    const list = await screen.findByRole("list", { name: "Models" })
    const byLine = within(list).getByText(/by Z\.ai/)
    // The geometry is on a lazy chunk, so the mark lands a microtask after the
    // row. `waitFor` is the await; the reserved box is what renders until then.
    await waitFor(() => expect(byLine.querySelector("svg")).not.toBeNull())

    await userEvent.click(screen.getByRole("radio", { name: "Table" }))
    // `closest("span")` would return the sub-line itself; the mark is its
    // sibling, so the assertion is on the parent.
    const subLine = await screen.findByText(/Z\.ai · 2 providers/)
    await waitFor(() =>
      expect(subLine.parentElement?.querySelector("svg")).not.toBeNull(),
    )
  })

  it("marks the makers and the providers in the rail", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })

    // Both groups fold until something in them is chosen, and a hidden row is
    // not in the accessibility tree.
    await user.click(screen.getByRole("button", { name: "Model makers" }))
    await user.click(screen.getByRole("button", { name: "Providers" }))

    // Both rail lists resolve at least one mark on this seed, so both reserve
    // the slot and every row in them carries one.
    const vendors = screen.getByRole("checkbox", { name: /Z\.ai/ })
    const provider = screen.getByRole("checkbox", { name: /Fireworks AI/ })
    await waitFor(() => {
      expect(vendors.closest("label")?.querySelector("svg")).not.toBeNull()
      expect(provider.closest("label")?.querySelector("svg")).not.toBeNull()
    })
  })

  it("opens a model from the description inside its card", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    const description = await screen.findByText("Z.ai's flagship.")
    expect(description.closest("a")).toHaveAccessibleName("Z.ai: GLM-5.3")
    await user.click(description)
    expect(await screen.findByText("opened a model")).toBeInTheDocument()
  })

  it.each(["List", "Table"])(
    "remembers %s after leaving and remounting the catalog",
    async (view) => {
      mockApi()
      const user = userEvent.setup()
      const first = renderPage(<ModelCatalogPage />)
      await user.click(await screen.findByRole("radio", { name: "Table" }))
      if (view === "List")
        await user.click(screen.getByRole("radio", { name: "List" }))
      first.unmount()
      renderPage(<ModelCatalogPage />)
      expect(await screen.findByRole("radio", { name: view })).toBeChecked()
      expect(
        await screen.findByRole(view === "Table" ? "grid" : "list", {
          name: "Models",
        }),
      ).toBeInTheDocument()
    },
  )

  it("keeps the view switch usable when browser storage is blocked", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("Storage blocked", "SecurityError")
    })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Storage blocked", "SecurityError")
    })
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("radio", { name: "Table" }))
    expect(
      await screen.findByRole("grid", { name: "Models" }),
    ).toBeInTheDocument()
  })

  it("falls back to list for an invalid saved view", async () => {
    localStorage.setItem("otari.dashboard.modelsView", "invalid")
    mockApi()
    renderPage(<ModelCatalogPage />)
    expect(
      await screen.findByRole("list", { name: "Models" }),
    ).toBeInTheDocument()
  })

  it("narrows the list to the provider the Providers page linked with", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />, "/models?provider=fireworks")

    const list = await screen.findByRole("list", { name: "Models" })
    expect(
      within(list).getByRole("link", { name: "Z.ai: GLM-5.3" }),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(within(list).queryByText(/Kimi K2.6/)).toBeNull(),
    )
    expect(screen.getByRole("checkbox", { name: "Fireworks AI" })).toBeChecked()
  })

  it("goes back from a model to the list as it was left", async () => {
    mockApi()
    renderWithModelPage()
    const user = userEvent.setup()

    await screen.findByRole("list", { name: "Models" })
    await user.type(
      screen.getByRole("searchbox", { name: "Search models" }),
      "glm",
    )
    await user.click(screen.getByRole("button", { name: "Capabilities" }))
    await user.click(screen.getByRole("checkbox", { name: "Reasoning" }))
    await user.click(screen.getByRole("button", { name: /Newest/ }))
    await user.click(screen.getByRole("option", { name: "Name" }))
    const list = screen.getByRole("list", { name: "Models" })
    await waitFor(() =>
      expect(within(list).queryByText(/Kimi K2.6/)).toBeNull(),
    )

    await user.click(within(list).getByRole("link", { name: "Z.ai: GLM-5.3" }))
    await user.click(await screen.findByRole("link", { name: "Models" }))

    const search = await screen.findByRole("searchbox", {
      name: "Search models",
    })
    expect(search).toHaveValue("glm")
    expect(screen.getByRole("checkbox", { name: "Reasoning" })).toBeChecked()
    expect(screen.getByRole("button", { name: /Name/ })).toBeInTheDocument()

    // Clear empties the search box too, which shows the URL while unfocused.
    await user.click(screen.getByRole("button", { name: "Clear" }))
    await waitFor(() => expect(search).toHaveValue(""))
  })

  it("returns to the list as it was left by the browser's Back too", async () => {
    mockApi()
    renderWithModelPage("/models?q=glm&capability=reasoning")
    const user = userEvent.setup()
    const list = await screen.findByRole("list", { name: "Models" })

    await user.click(within(list).getByRole("link", { name: "Z.ai: GLM-5.3" }))
    await user.click(
      await screen.findByRole("button", { name: "Browser back" }),
    )

    expect(
      await screen.findByRole("searchbox", { name: "Search models" }),
    ).toHaveValue("glm")
    expect(screen.getByRole("checkbox", { name: "Reasoning" })).toBeChecked()
  })

  it("links back to the list from a model opened from the table", async () => {
    localStorage.setItem("otari.dashboard.modelsView", "table")
    mockApi()
    renderWithModelPage("/models?q=glm&column=input&order=desc")
    const user = userEvent.setup()
    const table = await screen.findByRole("grid", { name: "Models" })

    await user.click(within(table).getByText("GLM-5.3"))

    const back = await screen.findByRole("link", { name: "Models" })
    const search = new URLSearchParams(back.getAttribute("href")?.split("?")[1])
    expect(search.get("q")).toBe("glm")
    expect(search.get("column")).toBe("input")
    expect(search.get("order")).toBe("desc")
  })

  it("reads every filter, sort and page from the URL", async () => {
    const fetchMock = mockApi()
    renderPage(
      <ModelCatalogPage />,
      "/models?q=glm&input=image&output=text&provider=fireworks&vendor=Z.ai" +
        "&type=video&capability=reasoning&context=128000&max_input=3&pricing=priced" +
        "&source=discovered&released=365&sort=name&page=1&size=50",
    )

    await screen.findByRole("list", { name: "Models" })
    await waitFor(() =>
      expect(firstListRequest(fetchMock).get("search")).toBe("glm"),
    )
    const request = firstListRequest(fetchMock)
    expect(request.getAll("input_modality")).toEqual(["image"])
    expect(request.getAll("output_modality")).toEqual(["text"])
    expect(request.getAll("provider")).toEqual(["fireworks"])
    expect(request.getAll("vendor")).toEqual(["Z.ai"])
    expect(request.getAll("type")).toEqual(["video"])
    expect(request.getAll("capability")).toEqual(["reasoning"])
    expect(request.get("min_context")).toBe("128000")
    expect(request.get("max_input")).toBe("3")
    expect(request.get("pricing")).toBe("priced")
    expect(request.get("source")).toBe("discovered")
    expect(request.get("released_within_days")).toBe("365")
    expect(request.get("sort")).toBe("name")
    expect(request.get("direction")).toBe("asc")
    expect(request.get("skip")).toBe("50")
    expect(request.get("limit")).toBe("50")
  })

  it("reads the table's sort from the URL", async () => {
    localStorage.setItem("otari.dashboard.modelsView", "table")
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />, "/models?column=input&order=desc")

    await screen.findByRole("grid", { name: "Models" })
    const request = firstListRequest(fetchMock)
    expect(request.get("sort")).toBe("input")
    expect(request.get("direction")).toBe("desc")
  })

  it("sends a search from the URL no longer than the API accepts", async () => {
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />, `/models?q=${"a".repeat(250)}`)

    await screen.findByRole("list", { name: "Models" })
    expect(firstListRequest(fetchMock).get("search")).toHaveLength(200)
  })

  it("edits the search in the middle without the caret jumping", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />, "/models?q=deepseek")
    const user = userEvent.setup()
    const search = await screen.findByRole("searchbox", {
      name: "Search models",
    })

    await user.type(search, "XY", {
      initialSelectionStart: 4,
      initialSelectionEnd: 4,
    })

    expect(search).toHaveValue("deepXYseek")
  })

  it("keeps both of two changes made before the URL catches up", async () => {
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Capabilities" }))

    // Both presses land in one tick, before the router commits the first, so
    // the second is handled with the list as it was before either.
    fireEvent.click(screen.getByRole("checkbox", { name: "Reasoning" }))
    fireEvent.click(screen.getAllByRole("checkbox", { name: "Image" })[0])

    await waitFor(() => {
      const last = new URL(
        String(fetchMock.mock.calls.at(-1)?.[0]),
        "http://localhost",
      ).searchParams
      expect(last.getAll("capability")).toEqual(["reasoning"])
      expect(last.getAll("input_modality")).toEqual(["image"])
    })
  })

  it("keeps two quick selections on the same filter", async () => {
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />)
    await screen.findByRole("list", { name: "Models" })

    // One tick, so the second press is handled with the list as it was before
    // the first, and builds its set of input modalities from that.
    fireEvent.click(screen.getAllByRole("checkbox", { name: "Text" })[0])
    fireEvent.click(screen.getAllByRole("checkbox", { name: "Image" })[0])

    await waitFor(() => {
      const last = new URL(
        String(fetchMock.mock.calls.at(-1)?.[0]),
        "http://localhost",
      ).searchParams
      expect(last.getAll("input_modality")).toEqual(["image", "text"])
    })
  })

  it("reads a hand-edited URL, falling back where the rail offers no such value", async () => {
    const fetchMock = mockApi()
    renderPage(
      <ModelCatalogPage />,
      "/models?sort=bogus&size=7&page=-2&capability=evil&pricing=free&vendor=-&output=image",
    )

    await screen.findByRole("list", { name: "Models" })
    const request = new URL(
      String(
        fetchMock.mock.calls
          .map(([input]) => String(input))
          .find((url) => url.includes(`${API_ROOT}/catalog/models?`)),
      ),
      "http://localhost",
    ).searchParams
    expect(request.get("sort")).toBe("released")
    expect(request.get("limit")).toBe("25")
    expect(request.get("skip")).toBe("0")
    expect(request.get("pricing")).toBe("all")
    expect(request.getAll("capability")).toEqual([])
    // `vendor=-` is the unknown vendor, whose facet value is blank.
    expect(request.getAll("vendor")).toEqual([""])
    expect(request.getAll("output_modality")).toEqual(["image"])
  })

  it("debounces search and sends the vendor term to the server", async () => {
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />)
    await screen.findByRole("list", { name: "Models" })
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
      await user.type(
        screen.getByRole("searchbox", { name: "Search models" }),
        "moonshot",
      )
      expect(
        fetchMock.mock.calls.some(([input]) =>
          String(input).includes("search="),
        ),
      ).toBe(false)
      await act(async () => {
        await vi.advanceTimersByTimeAsync(200)
      })
      const list = screen.getByRole("list", { name: "Models" })
      await waitFor(() =>
        expect(within(list).queryByText(/GLM-5.3/)).toBeNull(),
      )
      expect(within(list).getByText(/Kimi K2.6/)).toBeInTheDocument()
      expect(
        fetchMock.mock.calls.some(([input]) =>
          String(input).includes("search=moonshot"),
        ),
      ).toBe(true)
    } finally {
      vi.useRealTimers()
    }
  })

  it("narrows by a checkbox in the rail and says how many are in force", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    await screen.findByRole("list", { name: "Models" })
    // Capabilities is folded until something in it is chosen.
    await user.click(screen.getByRole("button", { name: "Capabilities" }))
    await user.click(screen.getByRole("checkbox", { name: "Reasoning" }))

    const list = screen.getByRole("list", { name: "Models" })
    await waitFor(() =>
      expect(within(list).queryByText(/Kimi K2.6/)).toBeNull(),
    )
    expect(within(list).getByText(/GLM-5.3/)).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /^Capabilities\s*1$/ }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Clear" }))
    expect(within(list).getByText(/Kimi K2.6/)).toBeInTheDocument()
  })

  it("narrows by the kind of model, and names each row's kind", async () => {
    mockApi({
      catalog: {
        ...CATALOG,
        models: [
          { ...GLM, type: "chat" },
          { ...KIMI, type: "image" },
        ],
        facets: { ...CATALOG.facets!, types: ["chat", "image"] },
      },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    const list = await screen.findByRole("list", { name: "Models" })
    expect(within(list).getByText("Chat")).toBeInTheDocument()
    // The kind group is open from the start: it is the first question asked of a catalog.
    await user.click(screen.getByRole("checkbox", { name: "Image generation" }))

    await waitFor(() => expect(within(list).queryByText(/GLM-5.3/)).toBeNull())
    expect(within(list).getByText(/Kimi K2.6/)).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /^Model kind\s*1$/ }),
    ).toBeInTheDocument()
  })

  it("narrows to models a zero data retention provider offers, and marks them", async () => {
    const asked: URLSearchParams[] = []
    const glm = { ...GLM, zero_data_retention_providers: ["fireworks"] }
    mockApi({
      list: (params) => {
        asked.push(params)
        const models =
          params.get("zero_data_retention") === "true" ? [glm] : [glm, KIMI]
        return { ...CATALOG, count: models.length, models }
      },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    const list = await screen.findByRole("list", { name: "Models" })
    expect(await within(list).findByText("Zero data retention")).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Data retention" }))
    await user.click(
      screen.getByRole("checkbox", { name: "Zero data retention only" }),
    )

    await waitFor(() =>
      expect(within(list).queryByText(/Kimi K2.6/)).toBeNull(),
    )
    expect(asked.at(-1)?.get("zero_data_retention")).toBe("true")
  })

  it("hands the table the same columns across a change that is not a data location", async () => {
    localStorage.setItem("otari.dashboard.modelsView", "table")
    columnsSeen.length = 0
    mockApi()
    renderPage(<ModelCatalogPage />, "/models?data_location=DE")
    const user = userEvent.setup()

    await screen.findByRole("grid", { name: "Models" })
    await user.type(
      screen.getByRole("searchbox", { name: "Search models" }),
      "k",
    )
    await waitFor(() => expect(columnsSeen.length).toBeGreaterThan(2))

    expect(new Set(columnsSeen).size).toBe(1)
  })

  it("explains only the locations it offers", async () => {
    const facets = (data_locations: string[]) => ({
      ...CATALOG.facets!,
      data_locations,
    })
    mockApi({ catalog: { ...CATALOG, facets: facets(["US"]) } })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Data location" }))
    // Neither the union nor Global is offered, so there is nothing to explain.
    expect(screen.queryByText(/includes its member states/)).toBeNull()
    expect(screen.queryByText(/declared global/)).toBeNull()
    cleanup()

    mockApi({ catalog: { ...CATALOG, facets: facets(["DE"]) } })
    renderPage(<ModelCatalogPage />)
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Data location" }))
    expect(
      screen.getByText("European Union includes its member states."),
    ).toBeInTheDocument()
    expect(screen.queryByText(/declared global/)).toBeNull()
    cleanup()

    mockApi({ catalog: { ...CATALOG, facets: facets(["GLOBAL"]) } })
    renderPage(<ModelCatalogPage />)
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Data location" }))
    expect(
      screen.getByText("Global matches only providers declared global."),
    ).toBeInTheDocument()
    expect(screen.queryByText(/member states/)).toBeNull()
  })

  it("narrows by data location, offering the union for its member states", async () => {
    const asked: URLSearchParams[] = []
    const glm = { ...GLM, data_locations: ["DE", "US"] }
    const kimi = { ...KIMI, data_locations: ["GLOBAL"] }
    const facets = {
      ...CATALOG.facets!,
      data_locations: ["DE", "GLOBAL", "US"],
    }
    mockApi({
      list: (params) => {
        asked.push(params)
        const models =
          params.get("data_location") === "EU" ? [glm] : [glm, kimi]
        return { ...CATALOG, count: models.length, models, facets }
      },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    const list = await screen.findByRole("list", { name: "Models" })
    expect(
      await within(list).findByText("Hosted in Germany, United States"),
    ).toBeVisible()
    expect(within(list).getByText("Hosted in Global")).toBeVisible()
    await user.click(screen.getByRole("button", { name: "Data location" }))
    // The facet holds no `EU`, but Germany is a member state, so the union is offered.
    expect(
      screen
        .getAllByRole("checkbox")
        .map(
          (box) =>
            box.getAttribute("aria-label") ?? box.closest("label")?.textContent,
        ),
    ).toEqual(
      expect.arrayContaining([
        "Global",
        "European Union",
        "Germany",
        "United States",
      ]),
    )
    expect(
      screen.getByText(
        "European Union includes its member states. Global matches only providers declared global.",
      ),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("checkbox", { name: "European Union" }))

    await waitFor(() =>
      expect(within(list).queryByText(/Kimi K2.6/)).toBeNull(),
    )
    expect(asked.at(-1)?.getAll("data_location")).toEqual(["EU"])
    expect(
      screen.getByRole("button", { name: /^Data location\s*1$/ }),
    ).toBeInTheDocument()
  })

  it("names a model's data locations on its card and in the table", async () => {
    const glm = { ...GLM, data_locations: ["US", "DE", "FR", "EU", "JP"] }
    mockApi({ catalog: { ...CATALOG, models: [glm, KIMI] } })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    const list = await screen.findByRole("list", { name: "Models" })
    expect(
      await within(list).findByText(
        "Hosted in European Union, France, Germany +2 more",
      ),
    ).toBeVisible()
    // A model with none declared says nothing about it.
    expect(within(list).queryAllByText(/Hosted in/)).toHaveLength(1)

    await user.click(screen.getByRole("radio", { name: "Table" }))
    expect(
      await screen.findByText(
        /· Hosted in European Union, France, Germany \+2 more/,
      ),
    ).toBeVisible()
  })

  it("narrows by what a model produces", async () => {
    mockApi({
      catalog: {
        ...CATALOG,
        models: [GLM, { ...KIMI, output_modalities: ["image"] }],
      },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Output modalities" }))
    // Two groups offer "Image"; the second is the output one.
    const image = screen.getAllByRole("checkbox", { name: "Image" })[1]
    await user.click(image as HTMLElement)

    const list = screen.getByRole("list", { name: "Models" })
    await waitFor(() => expect(within(list).queryByText(/GLM-5.3/)).toBeNull())
    expect(within(list).getByText(/Kimi K2.6/)).toBeInTheDocument()
  })

  it("offers the same rows as a table", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("radio", { name: "Table" }))

    const grid = await screen.findByRole("grid", { name: "Models" })
    expect(within(grid).getByText("GLM-5.3")).toBeInTheDocument()
    expect(within(grid).getByText("from $0.50 / 1M")).toBeInTheDocument()
    const row = within(grid).getByRole("row", { name: /GLM-5.3/ })
    await user.click(within(row).getByRole("gridcell", { name: "200K" }))
    expect(await screen.findByText("opened a model")).toBeInTheDocument()
  })

  it("opens a model when its card is pressed", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("link", { name: "Moonshot AI: Kimi K2.6" }),
    )

    expect(await screen.findByText("opened a model")).toBeInTheDocument()
  })

  it("requests one sorted page and complete facet metadata", async () => {
    const fetchMock = mockApi()
    renderPage(<ModelCatalogPage />)

    await screen.findByRole("list", { name: "Models" })

    const listCall = fetchMock.mock.calls
      .map(([input]) => String(input))
      .find((url) => url.includes(`${API_ROOT}/catalog/models?`))
    expect(listCall).toContain("limit=25")
    expect(listCall).toContain("skip=0")
    expect(listCall).toContain("include_facets=true")
    expect(listCall).toContain("sort=released")
  })

  it("uses server totals and choices even when they are absent from the page", async () => {
    const facets: CatalogFacets = {
      ...CATALOG.facets!,
      total_count: 1206,
      vendors: [
        ...CATALOG.facets!.vendors,
        { value: "Off-page vendor", vendor_slug: null },
      ],
    }
    mockApi({ catalog: { ...CATALOG, count: 1206, facets } })
    renderPage(<ModelCatalogPage />)

    await screen.findByRole("list", { name: "Models" })
    await userEvent.click(screen.getByRole("button", { name: "Model makers" }))
    expect(
      screen.getByRole("checkbox", { name: "Off-page vendor" }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/holds the first/)).not.toBeInTheDocument()
  })

  it("requests the next page and preserves the full result count", async () => {
    const fetchMock = mockApi({
      list: (params) => ({
        ...CATALOG,
        count: 26,
        facets: { ...CATALOG.facets!, total_count: 26 },
        models: params.get("skip") === "25" ? [KIMI] : [GLM],
      }),
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: /next/i }))
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([input]) =>
          String(input).includes("skip=25"),
        ),
      ).toBe(true),
    )
    const list = screen.getByRole("list", { name: "Models" })
    expect(await within(list).findByText(/Kimi K2.6/)).toBeInTheDocument()
    expect(within(list).queryByText(/GLM-5.3/)).toBeNull()
  })

  it("keeps the current rows visible until the next page arrives", async () => {
    let complete!: (response: CatalogResponse) => void
    mockApi({
      list: (params) =>
        params.get("skip") === "25"
          ? new Promise<CatalogResponse>((resolve) => {
              complete = resolve
            })
          : { ...CATALOG, count: 26, models: [GLM] },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: /next/i }))
    expect(await screen.findByText("Updating models…")).toHaveAttribute(
      "role",
      "status",
    )
    expect(
      within(screen.getByRole("list", { name: "Models" })).getByText(/GLM-5.3/),
    ).toBeInTheDocument()
    await act(async () => {
      complete({ ...CATALOG, count: 26, models: [KIMI] })
    })
    expect(
      await within(screen.getByRole("list", { name: "Models" })).findByText(
        /Kimi K2.6/,
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText("Updating models…")).not.toBeInTheDocument()
  })

  it("announces a refetch from beside the title, never from the list's own column", async () => {
    let complete: (response: CatalogResponse) => void = () => {}
    let first = true
    mockApi({
      list: () => {
        if (first) {
          first = false
          return { ...CATALOG, count: 26 }
        }
        return new Promise<CatalogResponse>((resolve) => {
          complete = resolve
        })
      },
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    const list = await screen.findByRole("list", { name: "Models" })

    // At rest the line is already mounted, empty, and shares a row with the
    // title: a refetch can only change its text, so nothing below it moves.
    const title = screen.getByRole("heading", { name: "Models" })
    const statusBesideTitle = () =>
      screen
        .getAllByRole("status")
        .find((each) => each.parentElement?.contains(title))
    const status = statusBesideTitle()!
    expect(status).toBeEmptyDOMElement()
    expect(status.parentElement).not.toContainElement(list)

    await user.click(screen.getByRole("button", { name: /next/i }))
    expect(await screen.findByText("Updating models…")).toBe(status)
    await act(async () => {
      complete({ ...CATALOG, count: 26, models: [KIMI] })
    })
    await waitFor(() => expect(status).toBeEmptyDOMElement())
    expect(statusBesideTitle()).toBe(status)
  })

  it("shows a request error and lets clearing filters recover the cached catalog", async () => {
    mockApi({
      list: (params) =>
        params.has("capability")
          ? jsonResponse({ detail: "Catalog temporarily unavailable" }, 503)
          : CATALOG,
    })
    renderPage(<ModelCatalogPage />)
    const user = userEvent.setup()
    await screen.findByRole("list", { name: "Models" })
    await user.click(screen.getByRole("button", { name: "Capabilities" }))
    await user.click(screen.getByRole("checkbox", { name: "Reasoning" }))
    expect(
      await screen.findByText("The catalog could not be loaded."),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Clear" }))
    const list = await screen.findByRole("list", { name: "Models" })
    expect(within(list).getByText(/GLM-5.3/)).toBeInTheDocument()
    expect(within(list).getByText(/Kimi K2.6/)).toBeInTheDocument()
    expect(
      screen.queryByText("The catalog could not be loaded."),
    ).not.toBeInTheDocument()
  })

  it("draws no truncation notice when the whole catalog arrived", async () => {
    mockApi()
    renderPage(<ModelCatalogPage />)

    await screen.findByRole("list", { name: "Models" })
    expect(screen.queryByText(/holds the first/)).not.toBeInTheDocument()
  })

  describe("a workspace's provider filters", () => {
    const workspaceId = "44444444-4444-4444-4444-444444444444"
    const context = organizationContext({
      workspace_memberships: [
        { workspace_id: workspaceId, name: "Platform", role: "owner" },
      ],
    })

    function renderFiltered(
      filters: Record<string, unknown>,
      hidden = 288,
      preview?: Record<string, unknown>,
    ) {
      const fetchMock = mockApi({
        context,
        preview,
        filters,
        list: (params) =>
          params.get("provider_filters") === "hidden"
            ? {
                ...CATALOG,
                count: 1,
                models: [KIMI],
                hidden_by_provider_filters: hidden,
              }
            : { ...CATALOG, hidden_by_provider_filters: hidden },
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )
      return fetchMock
    }

    it("names three allowed providers, counts the rest and links to the filters", async () => {
      renderFiltered({
        allowed_providers: ["mistral", "nebius", "ovhcloud", "verda"],
      })

      expect(
        await screen.findByText(
          /Prices come from your organization's allowed providers only: Mistral AI, Nebius, OVHcloud and 1 more\. 288 models are hidden\./,
        ),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("link", { name: "Change filters" }),
      ).toHaveAttribute("href", "/organization/provider-access")
    })

    it("names blocked providers and blocked model makers the way the filter dialog does", async () => {
      renderFiltered(
        { blocked_providers: ["deepinfra"], blocked_vendors: ["moonshot ai"] },
        2,
        {
          kept_models: 1,
          total_models: 3,
          providers: [
            {
              name: "deepinfra",
              display_name: "Deep Infra",
              model_count: 2,
              sources: ["hosted"],
            },
          ],
          vendors: [{ name: "Moonshot AI", model_count: 1 }],
        },
      )

      expect(
        await screen.findByText(
          /Your organization blocks DeepInfra\. Your organization blocks models by Moonshot AI\. 2 models are hidden\./,
        ),
      ).toBeInTheDocument()
    })

    it("lists the hidden models on demand, and goes back", async () => {
      const fetchMock = renderFiltered({ blocked_providers: ["fireworks"] }, 1)
      const user = userEvent.setup()

      expect(
        await screen.findByText(
          "1 model has no provider your organization allows.",
        ),
      ).toBeInTheDocument()
      await user.click(screen.getByRole("button", { name: "Show hidden" }))

      await waitFor(() => {
        const last = fetchMock.mock.calls
          .map(([input]) => String(input))
          .filter((call) => call.includes(`${API_ROOT}/catalog/models?`))
          .at(-1)
        expect(
          new URL(String(last), "http://localhost").searchParams.get(
            "provider_filters",
          ),
        ).toBe("hidden")
      })
      expect(
        await screen.findByText(
          /Showing the 1 model no provider your organization allows serves/,
        ),
      ).toBeInTheDocument()
      // A hidden model's card reads muted, as a filtered offering does.
      expect(
        await screen.findByRole("link", { name: "Moonshot AI: Kimi K2.6" }),
      ).toHaveClass("text-subtle")

      await user.click(screen.getByRole("button", { name: "Show allowed" }))
      // The allowed list is still cached, so going back reads nothing new.
      expect(
        await screen.findByText(
          "1 model has no provider your organization allows.",
        ),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("link", { name: "Z.ai: GLM-5.3" }),
      ).not.toHaveClass("text-subtle")
    })

    it("names a filtered row's providers in the table, two then +N more", async () => {
      localStorage.setItem("otari.dashboard.modelsView", "table")
      mockApi({
        context,
        filters: { allowed_providers: ["a", "b", "c"] },
        list: () => ({
          ...CATALOG,
          count: 1,
          models: [
            {
              ...GLM,
              providers: ["mistral", "nebius", "ovhcloud", "verda"],
              provider_count: 4,
            },
          ],
        }),
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )

      expect(
        await screen.findByText(/Mistral AI, Nebius \+2 more/),
      ).toBeInTheDocument()
    })

    it("says the filters hide every model rather than that none exist", async () => {
      mockApi({
        context,
        filters: { allowed_providers: ["gone"] },
        list: () => ({
          ...CATALOG,
          count: 0,
          models: [],
          facets: undefined,
          hidden_by_provider_filters: 2,
        }),
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )

      expect(
        await screen.findByText(
          "Provider access hides every model here. Choose Show hidden to see them.",
        ),
      ).toBeInTheDocument()
      expect(screen.queryByText(/No models yet/)).not.toBeInTheDocument()
    })

    it("says nothing where the organization sets no filter", async () => {
      renderFiltered({}, 0)

      await screen.findByRole("list", { name: "Models" })
      expect(
        screen.queryByRole("link", { name: "Change filters" }),
      ).not.toBeInTheDocument()
      expect(
        screen.queryByRole("button", { name: "Show hidden" }),
      ).not.toBeInTheDocument()
    })

    it("says which levels hide models, and sends the reader to the workspace's lists", async () => {
      mockApi({
        context: organizationContext({
          role: "member",
          workspace_memberships: [
            { workspace_id: workspaceId, name: "Platform", role: "member" },
          ],
        }),
        workspaceFilters: {
          blocked_providers: ["nebius"],
          organization: { blocked_providers: ["mistral"] },
        },
        list: () => ({ ...CATALOG, hidden_by_provider_filters: 2 }),
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )

      expect(
        await screen.findByText(
          "Your organization's and this workspace's provider filters hide 2 models.",
        ),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("link", { name: "Change filters" }),
      ).toHaveAttribute("href", `/workspaces/${workspaceId}?tab=providers`)
    })

    it("says nothing where a workspace's lists hide no model", async () => {
      const fetchMock = mockApi({
        context: organizationContext({
          role: "member",
          workspace_memberships: [
            { workspace_id: workspaceId, name: "Platform", role: "member" },
          ],
        }),
        workspaceFilters: { blocked_providers: ["nebius"] },
        list: () => ({ ...CATALOG, hidden_by_provider_filters: 0 }),
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )

      await waitFor(() =>
        expect(
          fetchMock.mock.calls.some(([input]) =>
            String(input).includes(
              `/workspaces/${workspaceId}/provider-filters`,
            ),
          ),
        ).toBe(true),
      )
      expect(screen.queryByText(/provider filters hide/)).toBeNull()
    })

    it("keeps a member's Models page free of the admin read and still names the hidden count", async () => {
      const memberContext = organizationContext({
        role: "member",
        workspace_memberships: [
          { workspace_id: workspaceId, name: "Platform", role: "member" },
        ],
      })
      const fetchMock = mockApi({
        context: memberContext,
        list: () => ({
          ...CATALOG,
          hidden_by_provider_filters: 1,
        }),
      })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelCatalogPage />
        </SelectedWorkspaceProvider>,
      )

      expect(
        await screen.findByText(
          "Your organization's provider filters hide 1 model.",
        ),
      ).toBeInTheDocument()
      expect(
        screen.queryByRole("link", { name: "Change filters" }),
      ).not.toBeInTheDocument()
      expect(
        fetchMock.mock.calls.some(([input]) =>
          String(input).includes("/organizations/me/provider-filters"),
        ),
      ).toBe(false)
    })
  })
})
