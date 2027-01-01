import {
  focusManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  CatalogModelDetail,
  CatalogModelSummary,
  CatalogOffering,
  CatalogResponse,
  OrganizationContext,
} from "@/client"
import { ModelDetailPage } from "@/features/models/ModelDetailPage"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import { LocationProbe, withRouter } from "@/tests/router"
import {
  findRowMenuItem,
  pressRowAction,
  rowMenuTriggers,
} from "@/tests/rowMenu"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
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
      zero_data_retention: true,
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
    /** Read on every request, so a test can change what the next read sees. */
    detail?: CatalogModelDetail | (() => CatalogModelDetail)
    filters?: Record<string, unknown> | (() => Record<string, unknown>)
  } = {},
) {
  const catalog = options.catalog ?? CATALOG
  const context = options.context ?? organizationContext()
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
      const detail =
        typeof options.detail === "function"
          ? options.detail()
          : (options.detail ?? GLM_DETAIL)
      // As the gateway answers: measured speed only when asked for.
      return jsonResponse(
        url.includes("include_speed=true")
          ? detail
          : {
              ...detail,
              offerings: detail.offerings.map((offering) => ({
                ...offering,
                speed_7d: null,
              })),
            },
      )
    }
    if (url.includes(`${API_ROOT}/catalog/models/`)) {
      return jsonResponse({ detail: "Model 'nope' not found" }, 404)
    }
    if (url.includes(`${API_ROOT}/catalog/models`)) return jsonResponse(catalog)
    if (url.includes("/organizations/me/provider-filters")) {
      const filters =
        typeof options.filters === "function"
          ? options.filters()
          : (options.filters ?? {})
      return jsonResponse({
        allowed_providers: null,
        blocked_providers: [],
        allowed_vendors: null,
        blocked_vendors: [],
        ...filters,
      })
    }
    if (url.includes(`${API_ROOT}/organizations/me`))
      return jsonResponse(context)
    return jsonResponse([])
  })
}

function renderPage(
  ui: ReactElement,
  url = "/models/z-ai/glm-5.3",
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } }),
) {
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
          {
            path: "/organization/provider-keys",
            element: <LocationProbe />,
          },
        ],
      }),
    },
  )
}

describe("ModelDetailPage", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("shows the model's facts and its offerings, cheapest first, with each price's source", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    expect(
      await screen.findByRole("heading", { name: "Z.ai: GLM-5.3" }),
    ).toBeInTheDocument()
    expect(screen.getByText("Z.ai's flagship.")).toBeInTheDocument()
    // Derived limits carry their rule: the largest any offering serves.
    expect(screen.getByText("up to 200K")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Models" })).toHaveAttribute(
      "href",
      "/models",
    )

    const offerings = screen.getByRole("grid", { name: "Offerings of GLM-5.3" })
    expect(
      within(offerings).getByRole("columnheader", { name: "Price from" }),
    ).toBeInTheDocument()
    const rows = within(offerings).getAllByRole("row").slice(1)
    expect(rows).toHaveLength(2)
    expect(
      within(rows[0] as HTMLElement).getByText("$0.075 / 1M"),
    ).toBeInTheDocument()
    expect(
      within(rows[0] as HTMLElement).getByText("DEFAULT"),
    ).toBeInTheDocument()
    expect(
      within(rows[1] as HTMLElement).getByText("Nebius"),
    ).toBeInTheDocument()
    expect(
      within(rows[1] as HTMLElement).getByText("CUSTOM"),
    ).toBeInTheDocument()
    // The selector is not a lane; it opens under the row a reader picks.
    expect(within(offerings).queryByText("nebius:zai-org/GLM-5.3")).toBeNull()
    // Providers this deployment has not configured are not listed.
    expect(screen.queryByText(/Also served by/)).toBeNull()
  })

  it("lists every capability under a heading, saying which the model has", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const section = await screen.findByRole("region", { name: "Capabilities" })
    const items = within(section).getAllByRole("listitem")
    expect(items.map((item) => item.textContent)).toEqual([
      expect.stringContaining("Reasoning: supported"),
      expect.stringContaining("Tool calling: supported"),
      expect.stringContaining("Structured output: not supported"),
      expect.stringContaining("Attachments: not supported"),
      expect.stringContaining("Temperature: supported"),
    ])
    // What each one means is a hover away, not printed on the page.
    expect(
      screen.queryByText("Can be held to a JSON schema you provide."),
    ).toBeNull()
    // Focus rather than hover: react-aria's hover never fires under jsdom.
    const trigger = within(section)
      .getByText("Structured output")
      .closest<HTMLElement>("[data-slot='tooltip-trigger']")
    act(() => trigger?.focus())
    expect(
      await screen.findByText("Can be held to a JSON schema you provide."),
    ).toBeInTheDocument()
  })

  it("marks each offering's provider", async () => {
    // Keyed on the provider type, which is what the instance is named after
    // until an operator renames it. Both offerings here resolve, so both rows
    // carry a mark rather than a tile.
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const offerings = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    const rows = within(offerings).getAllByRole("row").slice(1)
    // Lazy geometry: the reserved box renders first and the mark follows.
    await waitFor(() => {
      for (const row of rows) {
        expect(row.querySelector("svg")).not.toBeNull()
      }
    })
  })

  it("names the rules a price carries, under the offerings, and nothing when none does", async () => {
    const [nebius, ...rest] = GLM_DETAIL.offerings
    mockApi({
      detail: {
        ...GLM_DETAIL,
        offerings: [
          {
            ...(nebius as CatalogOffering),
            pricing: {
              ...(nebius as CatalogOffering).pricing!,
              rates: {
                text: { input: { price: 0.5 }, output: { price: 2 } },
                multipliers: [
                  { when: { service_tier: { equals: "flex" } }, factor: 0.5 },
                ],
              },
            },
          },
          ...rest,
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const rules = await screen.findByRole("list", {
      name: "Price rules of nebius:zai-org/GLM-5.3",
    })
    expect(
      screen.getByRole("heading", { name: "Price rules" }),
    ).toBeInTheDocument()
    expect(rules).toHaveTextContent(
      "×0.5 on every price when service tier is flex",
    )
    expect(
      screen.queryByRole("list", { name: /Price rules of fireworks/ }),
    ).toBeNull()
  })

  it("shows a price for media the model makes under Output, as the provider tables do", async () => {
    const [nebius] = GLM_DETAIL.offerings
    const offering = (
      unit: NonNullable<CatalogOffering["pricing"]>["unit"],
      input: number,
      output: number,
    ) => ({
      ...(nebius as CatalogOffering),
      pricing: {
        ...(nebius as CatalogOffering).pricing!,
        unit,
        input_price_per_million: input,
        output_price_per_million: output,
        rates: {},
      },
    })
    mockApi({
      detail: {
        ...GLM_DETAIL,
        type: "image",
        offerings: [offering("image", 40000, 0)],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const row = await screen.findByRole("row", { name: /Nebius/ })
    const [input, output] = within(row).getAllByRole("gridcell")
    expect(input).toHaveTextContent("—")
    expect(output).toHaveTextContent("$0.04 per image")
  })

  it("shows a minute of audio's two rates on their own sides", async () => {
    const [nebius] = GLM_DETAIL.offerings
    mockApi({
      detail: {
        ...GLM_DETAIL,
        type: "transcription",
        offerings: [
          {
            ...(nebius as CatalogOffering),
            pricing: {
              ...(nebius as CatalogOffering).pricing!,
              unit: "minute",
              input_price_per_million: 6000,
              output_price_per_million: 15000,
              rates: {},
            },
          },
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const row = await screen.findByRole("row", { name: /Nebius/ })
    const [input, output] = within(row).getAllByRole("gridcell")
    expect(input).toHaveTextContent("$0.006 per minute")
    expect(output).toHaveTextContent("$0.015 per minute")
  })

  it("draws no rules section where no price has a rule", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    expect(screen.queryByRole("heading", { name: "Price rules" })).toBeNull()
  })

  it("says which offerings are declared zero data retention", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const offerings = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    const marked = within(offerings)
      .getAllByRole("row")
      .slice(1)
      .filter((row) => row.textContent?.includes("Zero data retention"))
    expect(marked).toHaveLength(1)
    expect(marked[0]).toHaveTextContent("Fireworks")
  })

  it("names each offering's model ID under its provider", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
        return jsonResponse({
          ...GLM_DETAIL,
          offerings: [
            offering({}),
            offering({
              selector: "bedrock:global.zai.glm-5.3",
              short_selector: null,
              provider: "bedrock",
              provider_type: "bedrock",
            }),
            offering({
              selector: "bedrock:us.zai.glm-5.3",
              short_selector: null,
              provider: "bedrock",
              provider_type: "bedrock",
            }),
          ],
        })
      }
      if (url.includes(`${API_ROOT}/catalog/models`))
        return jsonResponse(CATALOG)
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(organizationContext())
      return jsonResponse([])
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const offerings = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    const headers = within(offerings).getAllByRole("rowheader")
    const byText = (id: string) =>
      headers.filter((header) => within(header).queryByText(id) !== null)
    expect(byText("global.zai.glm-5.3")).toHaveLength(1)
    expect(byText("us.zai.glm-5.3")).toHaveLength(1)
    expect(byText("zai-org/GLM-5.3")).toHaveLength(1)
  })

  it("records the press with the model it was for", async () => {
    resetTelemetrySpy()
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await userEvent.click(
      await screen.findByRole("button", { name: "Use this model" }),
    )

    expect(recordEvent).toHaveBeenCalledExactlyOnceWith(
      TELEMETRY_EVENTS.USE_MODEL_CLICKED,
      { model: "z-ai/glm-5.3", signed_in: true },
    )
  })

  it("opens the drawer with the request to send, to the gateway's pick or a pinned provider", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", { name: "Use this model" }),
    )

    const drawer = await screen.findByRole("dialog", { name: "Use this model" })
    // The model id first: the gateway picks the first offering in the catalog's order.
    expect(
      within(drawer).getByText(/first offering in the catalog's order/),
    ).toBeInTheDocument()
    const curl = within(drawer).getByLabelText("cURL") as HTMLTextAreaElement
    expect(curl.value).toContain('"model": "z-ai/glm-5.3"')
    expect(
      within(drawer).getByRole("link", { name: "API keys" }),
    ).toHaveAttribute("href", "/keys")

    // Pinning a provider swaps in that offering's short selector.
    await user.click(
      within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
    )
    await user.click(screen.getByRole("option", { name: /^Fireworks/ }))
    await waitFor(() =>
      expect(
        (within(drawer).getByLabelText("cURL") as HTMLTextAreaElement).value,
      ).toContain('"model": "fireworks:z-ai/glm-5.3"'),
    )
  })

  it("lets the selector in the drawer's header be copied and highlighted", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)
    const user = userEvent.setup()
    // A spy on userEvent's own clipboard stub, so `restoreAllMocks` undoes it.
    const writeText = vi.spyOn(navigator.clipboard, "writeText")

    await user.click(
      await screen.findByRole("button", { name: "Use this model" }),
    )
    const drawer = await screen.findByRole("dialog", { name: "Use this model" })

    await user.click(
      within(drawer).getByRole("button", { name: "Copy model selector" }),
    )
    expect(writeText).toHaveBeenCalledWith("z-ai/glm-5.3")

    // Everything outside the drawer's body is its drag handle. A drag across
    // the selector has to stay a text selection rather than pull the drawer
    // shut. jsdom has no pointer capture, which the drag takes as it starts.
    const setPointerCapture = vi.fn()
    Object.assign(drawer, { setPointerCapture, releasePointerCapture: vi.fn() })
    const selector = within(drawer).getByText("z-ai/glm-5.3")
    fireEvent.pointerDown(selector, { button: 0, clientX: 100, pointerId: 1 })
    fireEvent.pointerMove(selector, { clientX: 200, pointerId: 1 })
    expect(setPointerCapture).not.toHaveBeenCalled()
    expect(drawer.style.transform).toBe("")
    fireEvent.pointerUp(selector, { clientX: 200, pointerId: 1 })

    // The rest of the header still drags, so the drawer keeps its swipe to
    // dismiss.
    const heading = within(drawer).getByRole("heading", { name: /^Use / })
    fireEvent.pointerDown(heading, { button: 0, clientX: 100, pointerId: 2 })
    fireEvent.pointerMove(heading, { clientX: 140, pointerId: 2 })
    expect(setPointerCapture).toHaveBeenCalledWith(2)
  })

  it("names each offering's model ID among the drawer's providers", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
        return jsonResponse({
          ...GLM_DETAIL,
          offerings: [
            offering({
              selector: "bedrock:global.zai.glm-5.3",
              short_selector: null,
              provider: "bedrock",
              provider_type: "bedrock",
            }),
            offering({
              selector: "bedrock:us.zai.glm-5.3",
              short_selector: null,
              provider: "bedrock",
              provider_type: "bedrock",
            }),
          ],
        })
      }
      if (url.includes(`${API_ROOT}/catalog/models`))
        return jsonResponse(CATALOG)
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(organizationContext())
      return jsonResponse([])
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", { name: "Use this model" }),
    )
    const drawer = await screen.findByRole("dialog", { name: "Use this model" })
    await user.click(
      within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
    )

    expect(
      screen.getByRole("option", { name: /global\.zai\.glm-5\.3/ }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("option", { name: /us\.zai\.glm-5\.3/ }),
    ).toBeInTheDocument()
  })

  describe("the drawer's request", () => {
    /** GLM with each offering served on the routes given, in order. */
    const servedOn = (
      ...routes: NonNullable<CatalogOffering["endpoints"]>[]
    ): CatalogModelDetail => ({
      ...GLM_DETAIL,
      offerings: GLM_DETAIL.offerings.map((each, index) => ({
        ...each,
        endpoints: routes[index] ?? [],
      })),
    })

    async function openDrawer(detail: CatalogModelDetail) {
      mockApi({ detail })
      renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)
      const user = userEvent.setup()
      await user.click(
        await screen.findByRole("button", { name: "Use this model" }),
      )
      const drawer = await screen.findByRole("dialog", {
        name: "Use this model",
      })
      const curl = () =>
        (within(drawer).getByLabelText("cURL") as HTMLTextAreaElement).value
      return { user, drawer, curl }
    }

    it("calls the route the gateway's pick is served on", async () => {
      const { drawer, curl } = await openDrawer(servedOn(["/embeddings"]))

      expect(curl()).toContain(`${API_ROOT}/embeddings`)
      expect(within(drawer).getByText(/^Calls/)).toHaveTextContent(
        `Calls POST ${API_ROOT}/embeddings.`,
      )
      // One route needs no choice.
      expect(within(drawer).queryByRole("button", { name: /Route/ })).toBeNull()
    })

    it("follows the pinned offering's routes", async () => {
      const { user, drawer, curl } = await openDrawer(
        servedOn(["/embeddings"], ["/images/generations", "/images/edits"]),
      )

      await user.click(
        within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
      )
      await user.click(screen.getByRole("option", { name: /^Fireworks/ }))

      // Two routes: the first, in models.dev's order, until another is picked.
      await waitFor(() =>
        expect(curl()).toContain(`${API_ROOT}/images/generations`),
      )
      await user.click(
        within(drawer).getByRole("button", {
          name: new RegExp(`${API_ROOT}/images/generations`),
        }),
      )
      await user.click(
        screen.getByRole("option", { name: `${API_ROOT}/images/edits` }),
      )
      await waitFor(() => expect(curl()).toContain("-F image=@image.png"))
      expect(
        within(drawer).getByText(/with the path to your own file/),
      ).toHaveTextContent("Replace image.png with the path to your own file.")
    })

    it("opens another offering on its own first route", async () => {
      const { user, drawer, curl } = await openDrawer(
        servedOn(
          ["/responses", "/messages"],
          ["/chat/completions", "/messages"],
        ),
      )

      // A route picked on the gateway's pick, which the next offering lists second.
      await user.click(
        within(drawer).getByRole("button", {
          name: new RegExp(`${API_ROOT}/responses`),
        }),
      )
      await user.click(
        screen.getByRole("option", { name: `${API_ROOT}/messages` }),
      )
      await waitFor(() => expect(curl()).toContain(`${API_ROOT}/messages`))

      await user.click(
        within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
      )
      await user.click(screen.getByRole("option", { name: /^Fireworks/ }))

      await waitFor(() =>
        expect(curl()).toContain(`${API_ROOT}/chat/completions`),
      )

      // Back on the gateway's pick, the earlier choice is gone too.
      await user.click(
        within(drawer).getByRole("button", { name: /^Fireworks/ }),
      )
      await user.click(
        screen.getByRole("option", { name: "Let the gateway choose" }),
      )
      await waitFor(() => expect(curl()).toContain(`${API_ROOT}/responses`))
    })

    it("opens on the first route of a new gateway pick after a refresh", async () => {
      const detail = servedOn(
        ["/responses", "/messages"],
        ["/chat/completions", "/messages"],
      )
      mockApi({ detail })
      const client = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      })
      renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />, undefined, client)
      const user = userEvent.setup()
      await user.click(
        await screen.findByRole("button", { name: "Use this model" }),
      )
      const drawer = await screen.findByRole("dialog", {
        name: "Use this model",
      })
      const curl = () =>
        (within(drawer).getByLabelText("cURL") as HTMLTextAreaElement).value

      await user.click(
        within(drawer).getByRole("button", {
          name: new RegExp(`${API_ROOT}/responses`),
        }),
      )
      await user.click(
        screen.getByRole("option", { name: `${API_ROOT}/messages` }),
      )
      await waitFor(() => expect(curl()).toContain(`${API_ROOT}/messages`))

      // The gateway now picks Fireworks, which lists `/messages` second.
      mockApi({
        detail: {
          ...detail,
          resolves_to: detail.offerings[1]?.selector ?? null,
        },
      })
      await client.invalidateQueries()

      await waitFor(() =>
        expect(curl()).toContain(`${API_ROOT}/chat/completions`),
      )
    })

    it("says a speech request's voice differs by provider", async () => {
      const { drawer, curl } = await openDrawer(servedOn(["/audio/speech"]))

      expect(curl()).toContain('"voice": "alloy"')
      expect(
        within(drawer).getByText(/Voices differ by provider/),
      ).toHaveTextContent(
        "Voices differ by provider: if this one does not list alloy, use one it does.",
      )
    })

    it("names the package the Python request needs", async () => {
      const { user, drawer } = await openDrawer(servedOn(["/messages"]))

      await user.click(within(drawer).getByRole("button", { name: "Python" }))

      expect(
        (within(drawer).getByLabelText("Python") as HTMLTextAreaElement).value,
      ).toContain("from anthropic import Anthropic")
      expect(within(drawer).getByText("pip install anthropic")).toBeVisible()
    })

    it("falls back to chat, and says so, where no route is known", async () => {
      const { drawer, curl } = await openDrawer(servedOn())

      expect(curl()).toContain(`${API_ROOT}/chat/completions`)
      expect(
        within(drawer).getByText(/models.dev names no route for this offering/),
      ).toBeInTheDocument()
    })

    it("sends a decision route to its docs instead of a request", async () => {
      const { drawer } = await openDrawer(servedOn(["/decisions"]))

      expect(within(drawer).queryByLabelText("cURL")).toBeNull()
      expect(within(drawer).getByText(/decision_providers/)).toBeInTheDocument()
      expect(
        within(drawer).getByRole("link", { name: /How to ask for a decision/ }),
      ).toHaveAttribute(
        "href",
        expect.stringContaining("api-reference.md#decisions"),
      )
    })
  })

  it("offers a deployment operator no rate action on a deployment-supplied offering", async () => {
    const user = userEvent.setup()
    // Operating the deployment stopped being a pricing authority here when the
    // deployment price editor went away: rates are set per model on Providers,
    // which answers to the organization role, and a model the deployment
    // supplies the credential for is not an organization's to re-price. So the
    // cell states who prices it rather than offering an editor that no longer
    // exists.
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    expect(screen.queryByRole("link", { name: "Edit rate" })).toBeNull()
    expect(screen.getAllByText("Deployment priced").length).toBeGreaterThan(0)
    // Nothing on this page writes a price.
    expect(
      screen.queryByRole("button", { name: /set price|edit price/i }),
    ).toBeNull()
    expect(await findRowMenuItem(user, /^Set your rate/)).toBeNull()
  })

  it("gives a deployment operator its organization's own rate action", async () => {
    // On a single-tenant deployment the operator *is* the organization's
    // owner, so a gate that excluded them would leave the one caller who can set
    // a rate without the action to set it.
    const user = userEvent.setup()
    mockApi()
    GLM_DETAIL.offerings[0] = offering({
      credential: "organization",
      metadata_override_owner: "organization",
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await pressRowAction(user, "Set your rate for Nebius zai-org/GLM-5.3")
    expect(await screen.findByTestId("location")).toHaveTextContent(
      "/organization/provider-keys?override=nebius%3Azai-org%2FGLM-5.3",
    )
  })

  it("points an organization admin at its own rate override, not the deployment's price", async () => {
    const user = userEvent.setup()
    mockApi({
      context: organizationContext({
        role: "admin",
        deployment_operator: false,
      }),
    })
    // An offering on the organization's own key: the deployment does not settle
    // that upstream bill, so the override is the organization's to set.
    GLM_DETAIL.offerings[0] = offering({
      credential: "organization",
      metadata_override_owner: "organization",
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    expect(screen.queryByRole("link", { name: "Edit rate" })).toBeNull()
    await pressRowAction(user, "Set your rate for Nebius zai-org/GLM-5.3")
    expect(await screen.findByTestId("location")).toHaveTextContent(
      "/organization/provider-keys?override=nebius%3Azai-org%2FGLM-5.3",
    )
  })

  it("offers no override on an offering the deployment supplies the key for", async () => {
    const user = userEvent.setup()
    mockApi({
      context: organizationContext({
        role: "admin",
        deployment_operator: false,
      }),
    })
    GLM_DETAIL.offerings[0] = offering({ credential: "deployment" })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    expect(await screen.findAllByText("Deployment priced")).not.toHaveLength(0)
    expect(await findRowMenuItem(user, /^Set your rate/)).toBeNull()
  })

  it("lets a deployment operator set the details of a deployment offering", async () => {
    const user = userEvent.setup()
    const fetchSpy = mockApi({
      detail: { ...GLM_DETAIL, offerings: [offering({})] },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await pressRowAction(user, /^Edit details for /)
    await user.type(screen.getByLabelText("Context window"), "1048576")
    await user.click(screen.getByRole("button", { name: "Save details" }))

    await waitFor(() => {
      const put = fetchSpy.mock.calls.find(
        ([, init]) => (init as RequestInit | undefined)?.method === "PUT",
      )
      expect(String(put?.[0])).toContain(
        `${API_ROOT}/model-overrides/nebius%3Azai-org%2FGLM-5.3`,
      )
      const init = put?.[1] as RequestInit | undefined
      expect(JSON.parse(String(init?.body))).toEqual({
        context_window: 1048576,
        max_output_tokens: null,
        tool_call: null,
        reasoning: null,
        structured_output: null,
        input_modalities: null,
      })
    })
  })

  it("says who set an offering's limits", async () => {
    mockApi({
      detail: {
        ...GLM_DETAIL,
        offerings: [offering({ metadata_override: { context_window: 8192 } })],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    expect(await screen.findByText("Set by the operator")).toBeInTheDocument()
  })

  describe.each(["organization", "deployment"] as const)(
    "a hosted offering with %s metadata",
    (owner) => {
      it.each([
        ["creates", null, 8192],
        ["edits", 8192, 16384],
        ["clears", 8192, null],
      ] as const)(
        "%s the override without offering a rate change",
        async (_, before, after) => {
          const user = userEvent.setup()
          const org = owner === "organization"
          const context = organizationContext({
            role: org ? "admin" : "owner",
            deployment_operator: !org,
          })
          const row = offering({
            credential: "hosted",
            metadata_override_owner: owner,
            metadata_override:
              before === null ? null : { context_window: before },
          })
          const fetchSpy = mockApi({
            context,
            detail: { ...GLM_DETAIL, offerings: [row] },
          })
          renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

          expect(
            await screen.findByText("Deployment priced"),
          ).toBeInTheDocument()
          if (before === null) {
            expect(screen.queryByText(/^Set by /)).toBeNull()
          } else {
            expect(
              screen.getByText(
                org ? "Set by your organization" : "Set by the operator",
              ),
            ).toBeInTheDocument()
          }
          expect(await findRowMenuItem(user, /^Set your rate/)).toBeNull()
          await pressRowAction(user, /^Edit details for /)
          expect(screen.getByRole("dialog")).toHaveTextContent(
            org
              ? `Applies to everyone in ${context.organization.name} who uses ${row.selector}.`
              : `Applies to everyone who uses ${row.selector}.`,
          )
          const field = screen.getByLabelText("Context window")
          expect(field).toHaveValue(before?.toString() ?? "")
          await user.clear(field)
          if (after !== null) await user.type(field, String(after))
          await user.click(screen.getByRole("button", { name: "Save details" }))

          await waitFor(() => {
            const puts = fetchSpy.mock.calls.filter(
              ([, init]) => init?.method === "PUT",
            )
            expect(puts).toHaveLength(1)
            const [url, init] = puts[0]!
            const path = org
              ? "/organizations/me/model-overrides"
              : "/model-overrides"
            expect(String(url)).toBe(
              `${API_ROOT}${path}/${encodeURIComponent(row.selector)}`,
            )
            expect(JSON.parse(String(init?.body))).toEqual({
              context_window: after,
              max_output_tokens: null,
              tool_call: null,
              reasoning: null,
              structured_output: null,
              input_modalities: null,
            })
          })
        },
      )
    },
  )

  it("lets an organization admin set the details of its own offering only", async () => {
    const user = userEvent.setup()
    const fetchSpy = mockApi({
      context: organizationContext({
        role: "admin",
        deployment_operator: false,
      }),
      detail: {
        ...GLM_DETAIL,
        offerings: [
          offering({
            credential: "organization",
            metadata_override_owner: "organization",
          }),
          offering({
            selector: "together:zai-org/GLM-5.3",
            provider: "together",
            credential: "deployment",
          }),
          offering({
            selector: "fireworks:zai-org/GLM-5.3",
            provider: "fireworks",
            credential: "hosted",
            metadata_override_owner: "deployment",
          }),
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    await waitFor(() => expect(rowMenuTriggers()).toHaveLength(1))
    await pressRowAction(user, /^Edit details for /)
    await user.type(screen.getByLabelText("Max output tokens"), "65536")
    await user.click(screen.getByRole("button", { name: "Save details" }))

    await waitFor(() =>
      expect(
        fetchSpy.mock.calls.some(
          ([url, init]) =>
            (init as RequestInit | undefined)?.method === "PUT" &&
            String(url).includes(
              `${API_ROOT}/organizations/me/model-overrides/nebius%3Azai-org%2FGLM-5.3`,
            ),
        ),
      ).toBe(true),
    )
  })

  it("reads no speed until the viewer asks for it", async () => {
    const user = userEvent.setup()
    const fetchSpy = mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    const askedForSpeed = () =>
      fetchSpy.mock.calls.some(([url]) =>
        String(url).includes("include_speed=true"),
      )
    expect(askedForSpeed()).toBe(false)

    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )

    await waitFor(() => expect(askedForSpeed()).toBe(true))
    // The fixture's offering has none, so the click says so rather than doing nothing.
    expect(
      await screen.findByText(
        "Not enough of your requests in the last 7 days to measure.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Show measured speed" }),
    ).toBeNull()
  })

  it("keeps a way to ask for speed again after the request fails", async () => {
    const user = userEvent.setup()
    // A refusal for the first ask and the answer for the second. Each call
    // builds its own Response: a body can only be read once, so handing back
    // the same object has the retry read the body the failure already consumed.
    let speedAnswer: () => Response = () =>
      jsonResponse({ detail: "usage is unreadable" }, 500)
    let speedCalls = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/catalog/models/`)) {
        if (url.includes("include_speed=true")) {
          speedCalls += 1
          return speedAnswer()
        }
        return jsonResponse(GLM_DETAIL)
      }
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(organizationContext())
      return jsonResponse([])
    })

    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)
    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )

    expect(await screen.findByRole("alert")).toBeInTheDocument()
    // A failed read is worth asking again: nothing else on the page can.
    expect(
      screen.getByRole("button", { name: "Show measured speed" }),
    ).toBeInTheDocument()

    // The button is what asks again, so it has to survive the failure.
    expect(speedCalls).toBe(1)
    speedAnswer = () => jsonResponse(GLM_DETAIL)
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )
    expect(
      await screen.findByText(
        "Not enough of your requests in the last 7 days to measure.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Show measured speed" }),
    ).toBeNull()
  })

  it("takes only the speed from a measured read, so a saved detail lands at once", async () => {
    const user = userEvent.setup()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    // As the gateway answers: the detail the page renders reflects the save,
    // and both reads the page makes see it. A measured read sent after the save
    // is held until released, so the cached one, taken before it, is what the
    // page has while the refreshed detail lands.
    let contextWindow = 200_000
    let releaseMeasured = () => {}
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/catalog/models/`)) {
        const measured = url.includes("include_speed=true")
        const answer = () =>
          jsonResponse({
            ...GLM_DETAIL,
            context_window: contextWindow,
            offerings: [
              offering({
                context_window: contextWindow,
                speed_7d: measured
                  ? {
                      ttft_samples: 40,
                      ttft_ms_p50: 420,
                      ttft_ms_p95: 1800,
                      throughput_samples: 40,
                      output_tokens_per_second_p50: 87.4,
                      output_tokens_per_second_p95: 41,
                    }
                  : null,
              }),
            ],
          })
        if (measured && contextWindow !== 200_000) {
          return new Promise<Response>((resolve) => {
            releaseMeasured = () => resolve(answer())
          })
        }
        return answer()
      }
      if ((init as RequestInit | undefined)?.method === "PUT") {
        contextWindow = 1_000_000
        return jsonResponse({})
      }
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(organizationContext())
      return jsonResponse([])
    })

    const renderIt = () =>
      renderPage(
        <ModelDetailPage modelId="z-ai/glm-5.3" />,
        "/models/z-ai/glm-5.3",
        client,
      )

    const view = renderIt()
    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )
    await within(grid).findByRole("columnheader", { name: "Latency" })

    // Leaving and returning asks again: the measured read is still cached, but
    // the snapshot it took is not what the page renders while it is off.
    view.unmount()
    renderIt()
    const returned = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    expect(
      screen.getByRole("button", { name: "Show measured speed" }),
    ).toBeInTheDocument()
    // Nor does its speed show until asked for again.
    expect(
      within(returned).queryByRole("columnheader", { name: "Latency" }),
    ).toBeNull()
    // Asked again, the cached read answers: a snapshot from before the save.
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )
    await within(returned).findByRole("columnheader", { name: "Latency" })

    await pressRowAction(user, /^Edit details for /)
    const field = screen.getByLabelText("Context window")
    await user.clear(field)
    await user.type(field, "1000000")
    await user.click(screen.getByRole("button", { name: "Save details" }))

    // The refreshed detail wins over the snapshot, rather than being replaced by it.
    expect(await screen.findByText("up to 1M")).toBeInTheDocument()
    expect(screen.queryByText("up to 200K")).toBeNull()
    releaseMeasured()
  })

  it("shows how fast each offering answered the organization, at either percentile", async () => {
    const user = userEvent.setup()
    const speed = (
      p50: number,
      p95: number,
      rateP50: number,
      rateP95: number,
    ) => ({
      ttft_samples: 40,
      ttft_ms_p50: p50,
      ttft_ms_p95: p95,
      throughput_samples: 40,
      output_tokens_per_second_p50: rateP50,
      output_tokens_per_second_p95: rateP95,
    })
    mockApi({
      detail: {
        ...GLM_DETAIL,
        offerings: [
          offering({ speed_7d: speed(420, 1800, 87.4, 41) }),
          offering({
            selector: "together:zai-org/GLM-5.3",
            provider: "together",
          }),
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )
    expect(
      await within(grid).findByRole("columnheader", { name: "Latency" }),
    ).toBeInTheDocument()
    expect(within(grid).getByText("420 ms")).toBeInTheDocument()
    expect(within(grid).getByText("87 tok/s")).toBeInTheDocument()
    // Only the page says whose requests these are.
    expect(
      screen.getByText(/your own requests over 7 days/),
    ).toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: "P95" }))

    expect(within(grid).getByText("1.80 s")).toBeInTheDocument()
    expect(within(grid).getByText("41 tok/s")).toBeInTheDocument()
  })

  it("sorts by throughput at the percentile on show", async () => {
    const user = userEvent.setup()
    const rates = (p50: number, p95: number) => ({
      ttft_samples: 0,
      ttft_ms_p50: null,
      ttft_ms_p95: null,
      throughput_samples: 40,
      output_tokens_per_second_p50: p50,
      output_tokens_per_second_p95: p95,
    })
    mockApi({
      detail: {
        ...GLM_DETAIL,
        // Nebius is faster at the median and slower in the tail.
        offerings: [
          offering({ speed_7d: rates(200, 40) }),
          offering({
            selector: "together:zai-org/GLM-5.3",
            provider: "together",
            speed_7d: rates(100, 90),
          }),
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    const firstRow = () =>
      within(grid).getAllByRole("row").slice(1)[0] as HTMLElement
    await user.click(
      screen.getByRole("button", { name: "Show measured speed" }),
    )
    await user.click(
      await within(grid).findByRole("columnheader", { name: "Throughput" }),
    )
    expect(firstRow()).toHaveTextContent(/^Together AI/)

    await user.click(screen.getByRole("radio", { name: "P95" }))

    expect(firstRow()).toHaveTextContent(/^Nebius/)
  })

  it("leaves the speed columns out when no offering has been measured", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    expect(
      within(grid).queryByRole("columnheader", { name: "Latency" }),
    ).toBeNull()
    expect(screen.queryByRole("radiogroup")).toBeNull()
  })

  it("keeps the page read-only for a member", async () => {
    mockApi({
      context: organizationContext({
        role: "member",
        deployment_operator: false,
      }),
      detail: {
        ...GLM_DETAIL,
        offerings: [
          offering({
            credential: "hosted",
            metadata_override_owner: "organization",
          }),
        ],
      },
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    await screen.findByRole("grid", { name: "Offerings of GLM-5.3" })
    expect(rowMenuTriggers()).toHaveLength(0)
    expect(screen.queryByRole("link", { name: "Edit rate" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Add a provider" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Providers" })).toBeNull()
  })

  it("reports a model that does not exist rather than an empty page", async () => {
    mockApi()
    renderPage(<ModelDetailPage modelId="nope" />, "/models/nope")

    expect(await screen.findByRole("alert")).toHaveTextContent(/not found/)
    // The breadcrumb is gone, so the way back to the list is on the page.
    expect(screen.getByRole("link", { name: "Models" })).toHaveAttribute(
      "href",
      "/models",
    )
  })

  it("says why an offering is unpriced when defaults are off", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/catalog/models/z-ai/glm-5.3`)) {
        return jsonResponse({
          ...GLM_DETAIL,
          default_pricing: false,
          offerings: [
            offering({
              pricing: null,
              price_source: null,
              price_reference: null,
            }),
          ],
        })
      }
      if (url.includes(`${API_ROOT}/catalog/models`)) {
        return jsonResponse({ ...CATALOG, default_pricing: false })
      }
      if (url.includes(`${API_ROOT}/organizations/me`))
        return jsonResponse(organizationContext())
      return jsonResponse([])
    })
    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    expect(
      await screen.findByText(
        /Default pricing is off, so an offering with no stored rate/,
      ),
    ).toBeInTheDocument()
  })

  it("renders a metered rate alone when it differs from the provider's list price", async () => {
    // Without a metadata price on each offering the rates agree with models.dev
    // by construction and the absences below would hold for any page, so both
    // are set far from the metered rate.
    mockApi()
    GLM_DETAIL.offerings[0] = offering({
      price_source: "organization",
      metadata_input_price_per_million: 1,
      metadata_output_price_per_million: 4,
    })
    GLM_DETAIL.offerings[1] = offering({
      selector: "fireworks:accounts/fireworks/models/glm-5p3",
      short_selector: "fireworks:z-ai/glm-5.3",
      provider: "fireworks",
      provider_type: "fireworks",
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
      metadata_input_price_per_million: 0.2,
      metadata_output_price_per_million: 3,
    })

    renderPage(<ModelDetailPage modelId="z-ai/glm-5.3" />)

    const grid = await screen.findByRole("grid", {
      name: "Offerings of GLM-5.3",
    })
    const rows = within(grid).getAllByRole("row").slice(1)
    expect(rows).toHaveLength(2)
    expect(
      within(rows[0] as HTMLElement).getByRole("gridcell", {
        name: /\$0\.075/,
      }),
    ).toBeInTheDocument()
    expect(
      within(rows[1] as HTMLElement).getByRole("gridcell", { name: /\$0\.50/ }),
    ).toBeInTheDocument()

    expect(within(grid).queryByText(/list \$/i)).toBeNull()
    expect(within(grid).queryByText(/^list$/i)).toBeNull()
    expect(
      screen.queryByText(/differs from the price the provider publishes/i),
    ).toBeNull()

    expect(
      within(grid).getByRole("columnheader", { name: "Price from" }),
    ).toBeInTheDocument()
    expect(within(grid).getByText("DEFAULT")).toBeInTheDocument()
    expect(within(grid).getByText("YOUR RATE")).toBeInTheDocument()
  })

  describe("a workspace's provider filters", () => {
    const context = organizationContext({
      workspace_memberships: [
        {
          workspace_id: "44444444-4444-4444-4444-444444444444",
          name: "Platform",
          role: "owner",
        },
      ],
    })

    afterEach(() => {
      focusManager.setFocused(undefined)
    })

    function renderFiltered(
      detail: CatalogModelDetail | (() => CatalogModelDetail),
      filters: Record<string, unknown> | (() => Record<string, unknown>) = {},
    ) {
      mockApi({ context, detail, filters })
      renderPage(
        <SelectedWorkspaceProvider>
          <ModelDetailPage modelId="z-ai/glm-5.3" />
        </SelectedWorkspaceProvider>,
      )
    }

    it("tags a filtered offering with its rule, mutes it and prices from the allowed ones", async () => {
      renderFiltered(
        {
          ...GLM_DETAIL,
          offerings: GLM_DETAIL.offerings.map((offering) => ({
            ...offering,
            provider_filtered: offering.provider === "fireworks",
          })),
        },
        { blocked_providers: ["fireworks"] },
      )

      const offerings = await screen.findByRole("grid", {
        name: "Offerings of GLM-5.3",
      })
      const tag = await within(offerings).findByText(
        "Blocked by your organization",
      )
      expect(tag.closest(".text-subtle")).not.toBeNull()
      expect(
        within(offerings).getByText("zai-org/GLM-5.3").closest(".text-subtle"),
      ).toBeNull()
      // The headline counts what the workspace can use, as the table shows.
      expect(
        screen.getByText(
          /1 offering your organization can use, of 2; its filters set aside the rest\./,
        ),
      ).toBeInTheDocument()
      expect(screen.getByText("1 of 2")).toBeInTheDocument()
      expect(
        screen.getByText("allowed for your organization"),
      ).toBeInTheDocument()
      // Fireworks' input rate is cheaper, but it is filtered out.
      expect(screen.getAllByText("per 1M tokens, on Nebius")).toHaveLength(2)
      expect(
        screen.getByRole("button", { name: "Use this model" }),
      ).toBeInTheDocument()
    })

    it("names the workspace where its own lists set an offering aside", async () => {
      renderFiltered({
        ...GLM_DETAIL,
        offerings: GLM_DETAIL.offerings.map((offering) => ({
          ...offering,
          provider_filtered: offering.provider === "fireworks",
          filtered_by:
            offering.provider === "fireworks" ? ("workspace" as const) : null,
        })),
      })

      const offerings = await screen.findByRole("grid", {
        name: "Offerings of GLM-5.3",
      })
      expect(
        await within(offerings).findByText("Filtered out in this workspace"),
      ).toBeInTheDocument()
      expect(
        screen.getByText(/1 offering this workspace can use, of 2/),
      ).toBeInTheDocument()
      expect(screen.getByText("allowed in this workspace")).toBeInTheDocument()
    })

    it("tags an offering left off the allowed list as not allowed, not blocked", async () => {
      renderFiltered(
        {
          ...GLM_DETAIL,
          offerings: GLM_DETAIL.offerings.map((offering) => ({
            ...offering,
            provider_filtered: offering.provider === "fireworks",
          })),
        },
        { allowed_providers: ["nebius"] },
      )

      const offerings = await screen.findByRole("grid", {
        name: "Offerings of GLM-5.3",
      })
      expect(
        await within(offerings).findByText("Not allowed by your organization"),
      ).toBeInTheDocument()
      expect(
        within(offerings).queryByText("Blocked by your organization"),
      ).toBeNull()
    })

    it("moves a drawer's pin off a provider the filters ignore once the tab is back in focus", async () => {
      let isBlocked = false
      renderFiltered(
        () => ({
          ...GLM_DETAIL,
          offerings: GLM_DETAIL.offerings.map((offering) => ({
            ...offering,
            provider_filtered: isBlocked && offering.provider === "fireworks",
          })),
        }),
        () => (isBlocked ? { blocked_providers: ["fireworks"] } : {}),
      )
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Use this model" }),
      )
      const drawer = await screen.findByRole("dialog", {
        name: "Use this model",
      })
      await user.click(
        within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
      )
      await user.click(screen.getByRole("option", { name: /^Fireworks/ }))
      const curl = () =>
        (within(drawer).getByLabelText("cURL") as HTMLTextAreaElement).value
      await waitFor(() =>
        expect(curl()).toContain('"model": "fireworks:z-ai/glm-5.3"'),
      )

      // Saved from another tab, inside the reads' minute of freshness.
      isBlocked = true
      act(() => {
        focusManager.setFocused(false)
        focusManager.setFocused(true)
      })

      expect(
        await within(drawer).findByText(/Your organization blocks Fireworks/),
      ).toBeInTheDocument()
      expect(
        within(drawer).getByText(/so a request pinned to/),
      ).toHaveTextContent(
        "Your organization blocks Fireworks AI, so a request pinned to fireworks:z-ai/glm-5.3 is refused. The request below uses the default instead.",
      )
      expect(curl()).toContain('"model": "z-ai/glm-5.3"')
      expect(curl()).not.toContain("fireworks:")
      expect(
        within(drawer).getByRole("button", { name: /Let the gateway choose/ }),
      ).toBeInTheDocument()
    })

    it("offers no request once the filters leave an open drawer's model no provider", async () => {
      let isHidden = false
      renderFiltered(
        () => ({
          ...GLM_DETAIL,
          hidden_by_provider_filters: isHidden,
          offerings: GLM_DETAIL.offerings.map((offering) => ({
            ...offering,
            provider_filtered: isHidden,
          })),
        }),
        () => (isHidden ? { allowed_providers: ["groq"] } : {}),
      )
      const user = userEvent.setup()

      await user.click(
        await screen.findByRole("button", { name: "Use this model" }),
      )
      const drawer = await screen.findByRole("dialog", {
        name: "Use this model",
      })
      expect(within(drawer).getByLabelText("cURL")).toBeInTheDocument()

      isHidden = true
      act(() => {
        focusManager.setFocused(false)
        focusManager.setFocused(true)
      })

      expect(
        await within(drawer).findByText(
          /No allowed provider serves this model, so there is no request to make\./,
        ),
      ).toBeInTheDocument()
      expect(within(drawer).queryByLabelText("cURL")).toBeNull()
      expect(
        within(drawer).queryByRole("button", {
          name: /Let the gateway choose/,
        }),
      ).toBeNull()
    })

    it("says no allowed provider serves a hidden model, and offers the filters", async () => {
      renderFiltered({
        ...GLM_DETAIL,
        hidden_by_provider_filters: true,
        offerings: GLM_DETAIL.offerings.map((offering) => ({
          ...offering,
          provider_filtered: true,
        })),
      })

      expect(
        await screen.findByText(
          /No provider your organization allows serves this model\./,
        ),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("link", { name: "Change filters" }),
      ).toHaveAttribute("href", "/organization/provider-access")
      expect(screen.getByText("0 of 2")).toBeInTheDocument()
      expect(screen.getAllByText("no allowed provider")).toHaveLength(2)
      expect(
        screen.queryByRole("button", { name: "Use this model" }),
      ).not.toBeInTheDocument()
    })
  })
})
