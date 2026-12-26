import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  CatalogModelDetail,
  CatalogModelSummary,
  CatalogResponse,
} from "@/client"
import { PublicCatalogPage } from "@/features/models/PublicCatalogPage"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
import { rowMenuTriggers } from "@/tests/rowMenu"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
})

const GLM: CatalogModelSummary = {
  id: "z-ai/glm-5.3",
  name: "GLM-5.3",
  vendor: "Z.ai",
  family: "glm",
  capabilities: {
    reasoning: true,
    tool_call: true,
    structured_output: false,
    attachment: false,
    temperature: true,
  },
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

const GLM_DETAIL: CatalogModelDetail = {
  ...GLM,
  default_pricing: true,
  description: "Z.ai's flagship.",
  offerings: [
    {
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
        cache_read_price_per_million: null,
        cache_write_price_per_million: null,
        pricing_tiers: [],
        unit: "token",
      },
      price_source: "defaults",
      price_reference: "nebius:GLM-5.3",
    },
    {
      selector: "fireworks:accounts/fireworks/models/glm-5p3",
      short_selector: "fireworks:z-ai/glm-5.3",
      provider: "fireworks",
      provider_type: "fireworks",
      credential: "deployment",
      metadata_override_owner: "deployment",
      discovered: true,
      provider_filtered: false,
      zero_data_retention: false,
      context_window: 131_072,
      max_output_tokens: 16_384,
      quantization: null,
      pricing: null,
      price_source: null,
      price_reference: null,
    },
  ],
  hidden_by_provider_filters: false,
  also_available_from: [],
}

const CATALOG: CatalogResponse = {
  default_pricing: true,
  defaults_as_of: null,
  metadata_available: true,
  hidden_by_provider_filters: 0,
  count: 1,
  models: [GLM],
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
      return jsonResponse(GLM_DETAIL)
    }
    if (url.includes(`${API_ROOT}/catalog/models`)) return jsonResponse(CATALOG)
    return jsonResponse({ detail: "unexpected" })
  })
}

// No router on purpose: the page renders ahead of the session, where the app
// has not mounted one, so a component that reached for a router hook here
// would be the bug the test exists to catch.
function renderPage(
  modelId?: string,
  openSignup = false,
  overrides: Parameters<typeof bootstrap>[0] = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider
      value={bootstrap({
        public_catalog: true,
        open_signup: openSignup,
        ...overrides,
      })}
    >
      <QueryClientProvider client={client}>
        <PublicCatalogPage modelId={modelId} />
      </QueryClientProvider>
    </DeploymentProvider>,
  )
}

describe("PublicCatalogPage", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.history.replaceState(null, "", "/")
  })

  it("lists the catalog for a visitor and nothing to edit", async () => {
    const fetchMock = mockApi()
    renderPage()

    const list = await screen.findByRole("list", { name: "Models" })
    // A plain hash link, since there is no router ahead of the session.
    expect(
      within(list).getByRole("link", { name: "Z.ai: GLM-5.3" }),
    ).toHaveAttribute("href", "/models/z-ai/glm-5.3")
    expect(screen.getByText(/cheapest offering/)).toBeInTheDocument()
    // A visitor has no organization to ask about, and asking would be a 401.
    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).includes(`${API_ROOT}/organizations/me`),
      ),
    ).toBe(false)
  })

  it("opens filtered on the list a link names", async () => {
    const fetchMock = mockApi()
    window.history.replaceState(
      null,
      "",
      "/models?provider=mistral&provider=nebius&q=glm",
    )
    renderPage()

    await screen.findByRole("list", { name: "Models" })
    const requested = fetchMock.mock.calls
      .map(([url]) => new URL(String(url), "http://localhost"))
      .filter((url) => url.pathname.endsWith("/catalog/models"))
    expect(requested.length).toBeGreaterThan(0)
    for (const url of requested) {
      expect(url.searchParams.getAll("provider")).toEqual(["mistral", "nebius"])
      expect(url.searchParams.get("search")).toBe("glm")
    }
    expect(screen.getByRole("searchbox", { name: /search/i })).toHaveValue(
      "glm",
    )
  })

  it("shows a model's offerings without the links that need a session", async () => {
    mockApi()
    renderPage("z-ai/glm-5.3")

    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    expect(within(grid).getAllByRole("row")).toHaveLength(3)
    // Where a price comes from is the deployment's business, not a visitor's.
    expect(
      within(grid).queryByRole("columnheader", { name: "Price from" }),
    ).toBeNull()
    expect(screen.queryByRole("link", { name: "Edit rate" })).toBeNull()
    expect(rowMenuTriggers(grid)).toHaveLength(0)
    expect(screen.queryByRole("link", { name: /route across/ })).toBeNull()
    expect(screen.queryByText(/Your effective price/)).toBeNull()
    // The page's own back link, beside the navbar's Models link.
    expect(
      within(screen.getByRole("main")).getByRole("link", { name: "Models" }),
    ).toHaveAttribute("href", "/models")
  })

  it("starts an account from Use this model, sign-in while signup is closed", async () => {
    mockApi()
    renderPage("z-ai/glm-5.3")

    const use = await screen.findByRole("link", { name: "Use this model" })
    expect(use).toHaveAttribute("href", "/")
    // No drawer for a visitor: there is no key to send its request with.
    expect(screen.queryByRole("button", { name: "Use this model" })).toBeNull()
  })

  it("records a visitor's press as one made before signing in", async () => {
    resetTelemetrySpy()
    mockApi()
    renderPage("z-ai/glm-5.3", true)

    await userEvent.click(
      await screen.findByRole("link", { name: "Use this model" }),
    )

    expect(recordEvent).toHaveBeenCalledExactlyOnceWith(
      TELEMETRY_EVENTS.USE_MODEL_CLICKED,
      { model: "z-ai/glm-5.3", signed_in: false },
    )
  })

  it("starts an account from Use this model at signup where it is open", async () => {
    mockApi()
    renderPage("z-ai/glm-5.3", true)

    expect(
      await screen.findByRole("link", { name: "Use this model" }),
    ).toHaveAttribute("href", "/signup")
  })

  it("carries the site's navbar, and the logo goes back to the catalog without a site", async () => {
    mockApi()
    renderPage()

    const nav = screen.getByRole("navigation", { name: "Site" })
    const models = within(nav).getByRole("link", { name: "Models" })
    expect(models).toHaveAttribute("href", "/models")
    expect(models).toHaveAttribute("aria-current", "page")
    expect(within(nav).getByRole("link", { name: "Log in" })).toHaveAttribute(
      "href",
      "/",
    )
    expect(within(nav).getByRole("link", { name: "Docs" })).toHaveAttribute(
      "href",
      "https://docs.otari.ai/",
    )
    expect(within(nav).getByRole("link", { name: "GitHub" })).toHaveAttribute(
      "href",
      "https://github.com/mozilla-ai/otari",
    )
    // Signup is closed on this deployment, so there is nothing to offer.
    expect(within(nav).queryByRole("link", { name: "Sign up" })).toBeNull()
    expect(screen.getByRole("link", { name: "Otari home" })).toHaveAttribute(
      "href",
      "/models",
    )
    await screen.findByRole("list", { name: "Models" })
  })

  it("links the logo to the deployment's site and offers signup where it is open", async () => {
    mockApi()
    renderPage(undefined, true, {
      site_url: "https://otari.ai/",
      docs_url: "https://docs.example.com/",
    })

    expect(screen.getByRole("link", { name: "Otari home" })).toHaveAttribute(
      "href",
      "https://otari.ai/",
    )
    const nav = screen.getByRole("navigation", { name: "Site" })
    expect(within(nav).getByRole("link", { name: "Sign up" })).toHaveAttribute(
      "href",
      "/signup",
    )
    expect(within(nav).getByRole("link", { name: "Docs" })).toHaveAttribute(
      "href",
      "https://docs.example.com/",
    )
    await screen.findByRole("list", { name: "Models" })
  })

  it("opens the same destinations from the menu at phone width", async () => {
    mockApi()
    renderPage()
    const user = userEvent.setup()

    await user.click(screen.getByRole("button", { name: "Open menu" }))

    const menu = await screen.findByRole("dialog", { name: "Menu" })
    for (const name of ["Models", "Docs", "GitHub", "Log in"]) {
      expect(within(menu).getByRole("link", { name })).toBeInTheDocument()
    }
    expect(within(menu).getByRole("link", { name: "Models" })).toHaveAttribute(
      "aria-current",
      "page",
    )
  })
})
