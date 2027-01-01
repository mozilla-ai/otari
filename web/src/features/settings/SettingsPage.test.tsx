import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactElement } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type {
  ConfigField,
  CountryDatabaseStatus,
  GatewaySettings,
  HostedProvider,
  MailSettings,
  ReencryptHostedProvidersResult,
} from "@/client"
import { AuthProvider } from "@/features/auth/AuthContext"
import {
  fieldMatches,
  rateLimitRulesMatch,
  rulesCardAfter,
  SettingsPage,
} from "@/features/settings/SettingsPage"
import { API_ROOT } from "@/shared/api/client"
import { revealSetting } from "@/shared/helpers/revealSetting"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap } from "@/tests/fixtures"
import { pickOption } from "@/tests/select"

describe("fieldMatches", () => {
  const field: ConfigField = {
    key: "model_cache_ttl_seconds",
    value: 300,
    type: "int",
    settable: true,
    group: "Models & discovery",
    description: "TTL for the discovery cache.",
  }

  it("matches an empty query", () => {
    expect(fieldMatches(field, "")).toBe(true)
  })

  it("matches a substring of the key, description, or group", () => {
    expect(fieldMatches(field, "cache")).toBe(true)
    expect(fieldMatches(field, "discovery")).toBe(true)
    expect(fieldMatches(field, "ttl for")).toBe(true)
  })

  it("matches a fuzzy subsequence of the key", () => {
    expect(fieldMatches(field, "mctts")).toBe(true)
  })

  it("does not match unrelated text", () => {
    expect(fieldMatches(field, "database")).toBe(false)
  })
})

describe("rulesCardAfter", () => {
  const all = [
    { name: "Server & database" },
    { name: "Rate limiting & CORS" },
    { name: "Observability" },
  ]

  it("follows the rate limiting group", () => {
    expect(rulesCardAfter(all, all)).toBe(1)
  })

  it("keeps its place when a filter hides that group", () => {
    const shown = [{ name: "Server & database" }, { name: "Observability" }]
    expect(rulesCardAfter(shown, all)).toBe(0)
    expect(rulesCardAfter([{ name: "Observability" }], all)).toBe(-1)
  })

  it("goes last when the settings name no rate limiting group", () => {
    const other = [{ name: "Server & database" }, { name: "Observability" }]
    expect(rulesCardAfter(other, other)).toBe(1)
  })
})

describe("rateLimitRulesMatch", () => {
  it("is found by what it limits and by its name", () => {
    expect(rateLimitRulesMatch("")).toBe(true)
    expect(rateLimitRulesMatch("rate")).toBe(true)
    expect(rateLimitRulesMatch("tokens per minute")).toBe(true)
    expect(rateLimitRulesMatch("rate_limits")).toBe(true)
    expect(rateLimitRulesMatch("database")).toBe(false)
  })
})

const CONFIG: ConfigField[] = [
  {
    key: "host",
    value: "0.0.0.0",
    type: "str",
    settable: false,
    group: "Server & database",
    description: "Host to bind.",
  },
  {
    key: "cors_allow_origins",
    value: [],
    type: "list",
    settable: false,
    group: "Server & database",
    description: "Allowed origins.",
  },
  {
    key: "budget_strategy",
    value: "for_update",
    type: "str",
    settable: false,
    group: "Metering & budgets",
    description: "Budget strategy.",
  },
  {
    key: "model_discovery",
    value: true,
    type: "bool",
    settable: true,
    group: "Models & discovery",
    description: "Auto-discover models.",
  },
  {
    key: "default_pricing",
    value: false,
    type: "bool",
    settable: true,
    group: "Metering & budgets",
    description: "Community default pricing.",
  },
  {
    key: "require_pricing",
    value: false,
    type: "bool",
    settable: true,
    group: "Metering & budgets",
    description: "Reject unpriced models.",
  },
  {
    key: "model_cache_ttl_seconds",
    value: 300,
    type: "int",
    settable: true,
    group: "Models & discovery",
    description: "Discovery cache TTL.",
  },
  {
    key: "stream_missing_usage_policy",
    value: "estimate",
    type: "str",
    settable: true,
    group: "Metering & budgets",
    description: "How to bill a streamed response with no usage.",
    options: ["estimate", "fail", "allow_free"],
  },
  {
    key: "model_discovery_negative_ttl_seconds",
    value: 30,
    type: "float",
    settable: true,
    group: "Models & discovery",
    description: "Negative discovery cache TTL.",
    minimum: 0,
  },
  {
    key: "model_discovery_timeout_seconds",
    value: 10,
    type: "float",
    settable: true,
    group: "Models & discovery",
    description: "Per-provider discovery timeout.",
    exclusive_minimum: 0,
  },
  {
    key: "vision_describe_model",
    value: null,
    type: "str",
    settable: true,
    group: "Vision & file understanding",
    description: "Model used to caption images.",
  },
]

const SETTINGS: GatewaySettings = {
  version: "1.2.3",
  model_discovery: true,
  default_pricing: false,
  require_pricing: false,
  master_key_source: "generated",
  secret_key_configured: true,
  config: CONFIG,
}

const MAIL_SETTINGS: MailSettings = {
  transport: "none",
  enabled: false,
  ready: false,
  from_email: null,
  from_name: "Otari",
  public_base_url: null,
  missing: ["smtp_host", "mail_from_email", "public_base_url"],
}

const NO_COUNTRY_DATABASE: CountryDatabaseStatus = {
  stored: null,
  client_country_database_set: false,
}

function storedProvider(name: string, decryptable = true): HostedProvider {
  return {
    name,
    provider: name,
    enabled: true,
    has_api_key: true,
    api_key_last4: "1234",
    decryptable,
    private_inference: false,
    serves_unlisted_models: false,
    zero_data_retention: false,
    shadows_config: false,
    source: "database",
  }
}

function renderWithClient(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <DeploymentProvider value={bootstrap()}>
        <AuthProvider>{ui}</AuthProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
  )
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

// Serves the settings, and echoes PATCH bodies back merged onto the base (both
// the top-level flags and the matching config entries) so the UI reflects the
// change after a round trip, like the real backend.
function mockApi(
  initial: GatewaySettings = SETTINGS,
  stored: HostedProvider[] = [],
  reencryptResult: ReencryptHostedProvidersResult = {
    reencrypted: 1,
    skipped: 0,
    unreadable: 0,
  },
) {
  let current = initial
  let storedList = [...stored]
  return vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()
      if (
        url.includes(`${API_ROOT}/hosted-providers/reencrypt`) &&
        method === "POST"
      ) {
        storedList = storedList.map((provider) => ({
          ...provider,
          decryptable: reencryptResult.unreadable === 0,
        }))
        return jsonResponse(reencryptResult)
      }
      if (url.includes(`${API_ROOT}/hosted-providers`)) {
        return jsonResponse({ data: storedList, count: storedList.length })
      }
      // Ahead of the /v1/settings branch below, which would otherwise answer
      // the mail card's request with the whole settings payload.
      if (url.includes(`${API_ROOT}/settings/mail`)) {
        return jsonResponse(MAIL_SETTINGS)
      }
      if (url.includes(`${API_ROOT}/settings/country-database`)) {
        return jsonResponse(NO_COUNTRY_DATABASE)
      }
      if (url.includes(`${API_ROOT}/settings/master-key/rotate`)) {
        return jsonResponse({ master_key: "otari-mk-new" })
      }
      if (url.includes(`${API_ROOT}/settings`)) {
        if (method === "PATCH") {
          const body = JSON.parse(String(init?.body)) as Record<string, unknown>
          current = {
            ...current,
            ...body,
            config: current.config.map((field) =>
              field.key in body
                ? { ...field, value: body[field.key] as ConfigField["value"] }
                : field,
            ),
          }
        }
        return jsonResponse(current)
      }
      return jsonResponse([])
    })
}

// The same settings after a second operator raised the cache TTL and named a
// describe model, with this operator's own switch flip alongside them.
const MOVED_SETTINGS: GatewaySettings = {
  ...SETTINGS,
  model_discovery: false,
  config: SETTINGS.config.map((field) => {
    if (field.key === "model_cache_ttl_seconds") return { ...field, value: 900 }
    if (field.key === "model_discovery") return { ...field, value: false }
    if (field.key === "vision_describe_model") {
      return { ...field, value: "ollama/qwen2-vl" }
    }
    return field
  }),
}

// Serves `before` until a PATCH lands and `after` from then on: a second
// operator's change reaches this page on the response to its own save, which
// writes the whole settings payload back into the cache.
function mockApiMovingTo(before: GatewaySettings, after: GatewaySettings) {
  let current = before
  return vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      if (url.includes(`${API_ROOT}/settings/mail`)) {
        return jsonResponse(MAIL_SETTINGS)
      }
      if (url.includes(`${API_ROOT}/settings/country-database`)) {
        return jsonResponse(NO_COUNTRY_DATABASE)
      }
      if (url.includes(`${API_ROOT}/settings`)) {
        if ((init?.method ?? "GET").toUpperCase() === "PATCH") current = after
        return jsonResponse(current)
      }
      return jsonResponse([])
    })
}

describe("SettingsPage", () => {
  beforeEach(() => {
    window.localStorage.setItem("otari.dashboard.hasSession", "1")
  })
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("offers the rate limit rules", async () => {
    mockApi()

    renderWithClient(<SettingsPage />)

    await screen.findByText(/Version 1.2.3/)
    expect(screen.getByText("Rate limit rules")).toBeInTheDocument()
  })

  it("holds the cards under the config groups until the groups answer, reading them meanwhile", async () => {
    let answerSettings: (response: Response) => void = () => {}
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input)
        if (url.includes(`${API_ROOT}/settings/mail`)) {
          return jsonResponse(MAIL_SETTINGS)
        }
        if (url.includes(`${API_ROOT}/settings/country-database`)) {
          return jsonResponse(NO_COUNTRY_DATABASE)
        }
        if (url.endsWith(`${API_ROOT}/settings`)) {
          return new Promise<Response>((resolve) => {
            answerSettings = resolve
          })
        }
        return jsonResponse([])
      })

    renderWithClient(<SettingsPage />)

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([input]) =>
          String(input).includes(`${API_ROOT}/settings/mail`),
        ),
      ).toBe(true),
    )
    expect(screen.queryByText("Email delivery")).not.toBeInTheDocument()

    answerSettings(jsonResponse(SETTINGS))

    expect(await screen.findByText("Email delivery")).toBeInTheDocument()
  })

  it("reflects the current settings on its switches", async () => {
    mockApi()

    renderWithClient(<SettingsPage />)

    // Wait for the settings to load (the switch renders unchecked while loading).
    await screen.findByText(/Version 1.2.3/)
    expect(
      screen.getByRole("switch", { name: "model_discovery" }),
    ).toHaveAttribute("aria-checked", "true")
    expect(
      screen.getByRole("switch", { name: "default_pricing" }),
    ).toHaveAttribute("aria-checked", "false")
    expect(screen.getByText("Credential security")).toBeInTheDocument()
    expect(
      screen.getByText("OTARI_SECRET_KEY=<new-key>,<old-key>"),
    ).toBeInTheDocument()
  })

  it("patches a setting when its switch is toggled", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    // Wait for settings to load: the switch renders disabled until then, so
    // clicking too early is ignored.
    await screen.findByText(/Version 1.2.3/)

    await user.click(screen.getByRole("switch", { name: "model_discovery" }))

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(call).toBeDefined()
    expect(String(call?.[0])).toContain(`${API_ROOT}/settings`)
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      model_discovery: false,
    })

    // The switch reflects the new value after the round trip.
    expect(
      await screen.findByRole("switch", { name: "model_discovery" }),
    ).toHaveAttribute("aria-checked", "false")
  })

  it("regenerates the master key in a one-time dialog without dropping the settings view", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.click(screen.getByRole("button", { name: "Regenerate" }))
    expect(
      screen.getByRole("alertdialog", { name: "Regenerate master key?" }),
    ).toBeInTheDocument()
    // Regeneration hands this session the deployment master key, so the gateway
    // asks for the caller's password and the dialog will not submit without it.
    await user.type(
      screen.getByLabelText("Your current password"),
      "hunter2-hunter2",
    )
    await user.click(screen.getByRole("button", { name: "Regenerate key" }))
    const rotateCall = fetchMock.mock.calls.find(([url]) =>
      String(url).includes("master-key/rotate"),
    )
    expect(JSON.parse(String(rotateCall?.[1]?.body))).toEqual({
      current_password: "hunter2-hunter2",
    })

    const keyField = await screen.findByLabelText("New master key")
    expect(keyField).not.toHaveValue("otari-mk-new")
    expect(keyField).toHaveAttribute("autocomplete", "off")
    expect(keyField).toHaveAttribute("data-1p-ignore")
    expect(keyField).toHaveAttribute("data-lpignore", "true")

    await user.click(
      screen.getByRole("button", { name: "Show New master key" }),
    )
    expect(await screen.findByDisplayValue("otari-mk-new")).toBeInTheDocument()
    expect(
      screen.getByRole("alertdialog", { name: "Master key regenerated" }),
    ).toBeInTheDocument()
    expect(screen.getByText("Credential security")).toBeInTheDocument()

    await user.keyboard("{Escape}")
    expect(screen.getByDisplayValue("otari-mk-new")).toBeInTheDocument()

    await user.click(
      screen.getByRole("button", { name: "I’ve saved this key" }),
    )
    expect(screen.queryByDisplayValue("otari-mk-new")).not.toBeInTheDocument()

    // Auth rides the HttpOnly session cookie (re-minted server-side by the
    // rotation response), so requests carry no Authorization header at all.
    await user.click(screen.getByRole("switch", { name: "default_pricing" }))
    const patched = () =>
      fetchMock.mock.calls.find(([, init]) => (init?.method ?? "") === "PATCH")
    await waitFor(() => expect(patched()).toBeDefined())
    const patch = patched()
    expect(new Headers(patch?.[1]?.headers).get("Authorization")).toBeNull()
  })

  it("explains when a master key is managed in configuration", async () => {
    mockApi({ ...SETTINGS, master_key_source: "configured" })

    renderWithClient(<SettingsPage />)

    expect(
      await screen.findByText(
        /uses a key managed through OTARI_MASTER_KEY or config.yml/,
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Managed in configuration" }),
    ).toBeDisabled()
  })

  it("re-encrypts stored provider keys from the Credential security category", async () => {
    const fetchMock = mockApi(SETTINGS, [storedProvider("openai")])
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText("Credential security")

    await user.click(
      screen.getByRole("button", { name: "Re-encrypt provider keys" }),
    )

    const call = fetchMock.mock.calls.find(
      ([url, init]) =>
        String(url).endsWith(`${API_ROOT}/hosted-providers/reencrypt`) &&
        (init?.method ?? "") === "POST",
    )
    expect(call).toBeDefined()
    expect(
      await screen.findByText(/Re-encrypted 1 provider key/),
    ).toBeInTheDocument()
  })

  it("does not report the rotation complete while the provider keys failed to re-encrypt", async () => {
    const fetchMock = mockApi(SETTINGS, [storedProvider("openai")])
    const answer = fetchMock.getMockImplementation()
    fetchMock.mockImplementation(async (input, init) => {
      if (String(input).includes(`${API_ROOT}/hosted-providers/reencrypt`)) {
        return new Response(JSON.stringify({ detail: "boom" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        })
      }
      return answer ? answer(input, init) : jsonResponse({})
    })
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText("Credential security")
    await user.click(
      screen.getByRole("button", { name: "Re-encrypt provider keys" }),
    )

    expect(await screen.findByText("boom")).toBeInTheDocument()
    expect(screen.queryByText(/Re-encrypted \d+ provider key/)).toBeNull()
  })

  it("keeps the old secret key configured after a re-encrypt", async () => {
    mockApi(SETTINGS, [storedProvider("openai")])

    renderWithClient(<SettingsPage />)

    const steps = await screen.findByText(/keep the old key in/)
    expect(steps).toHaveTextContent(
      "restart with OTARI_SECRET_KEY=<new-key>,<old-key>.",
    )
    expect(steps).not.toHaveTextContent("once none are unreadable")
    expect(
      screen.getAllByRole("link", { name: /rotate the key/i })[0],
    ).toHaveAttribute(
      "href",
      "https://github.com/mozilla-ai/otari/blob/main/docs/configuration.md#runtime-provider-management",
    )
  })

  it("shows unreadable provider key recovery guidance in the Credential security category", async () => {
    mockApi(SETTINGS, [storedProvider("openai", false)])

    renderWithClient(<SettingsPage />)

    expect(
      await screen.findByText(/1 stored provider key cannot be decrypted/),
    ).toBeInTheDocument()
  })

  it("enables default pricing from off", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.click(screen.getByRole("switch", { name: "default_pricing" }))

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      default_pricing: true,
    })
  })

  it("changes the stream policy through its select", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await pickOption(user, "stream_missing_usage_policy", "fail")

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      stream_missing_usage_policy: "fail",
    })
  })

  it("saves an integer setting only after Save is pressed", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("spinbutton", {
      name: "model_cache_ttl_seconds",
    })
    await user.clear(input)
    await user.type(input, "60")

    // Nothing is sent while typing.
    expect(
      fetchMock.mock.calls.some(([, init]) => (init?.method ?? "") === "PATCH"),
    ).toBe(false)

    await user.click(
      screen.getByRole("button", { name: "Save model_cache_ttl_seconds" }),
    )

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      model_cache_ttl_seconds: 60,
    })
  })

  it("renders startup-only fields read-only, with no control", async () => {
    mockApi()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    // The host row shows its value and a startup-only marker, and offers no
    // interactive control keyed by its name.
    expect(screen.getByText("host")).toBeInTheDocument()
    expect(screen.getAllByText("startup-only").length).toBeGreaterThan(0)
    expect(screen.queryByRole("switch", { name: "host" })).toBeNull()
    expect(screen.queryByRole("spinbutton", { name: "host" })).toBeNull()
  })

  it("saves a free-text (nullable) setting", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("textbox", { name: "vision_describe_model" })
    await user.type(input, "ollama/qwen2-vl")
    await user.click(
      screen.getByRole("button", { name: "Save vision_describe_model" }),
    )

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      vision_describe_model: "ollama/qwen2-vl",
    })
  })

  it("clears a nullable setting to null when the field is emptied", async () => {
    // Start with the describe model set, then clear it: the PATCH must send an
    // explicit null (not "") so the backend distinguishes "unset" from "omitted".
    const withValue = {
      ...SETTINGS,
      config: SETTINGS.config.map((field) =>
        field.key === "vision_describe_model"
          ? { ...field, value: "ollama/qwen2-vl" }
          : field,
      ),
    }
    const fetchMock = mockApi(withValue)
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.clear(
      screen.getByRole("textbox", { name: "vision_describe_model" }),
    )
    await user.click(
      screen.getByRole("button", { name: "Save vision_describe_model" }),
    )

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      vision_describe_model: null,
    })
  })

  it("saves a decimal to a float setting", async () => {
    const fetchMock = mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("spinbutton", {
      name: "model_discovery_negative_ttl_seconds",
    })
    await user.clear(input)
    await user.type(input, "7.5")
    await user.click(
      screen.getByRole("button", {
        name: "Save model_discovery_negative_ttl_seconds",
      }),
    )

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      model_discovery_negative_ttl_seconds: 7.5,
    })
  })

  it("disables Save at 0 for a gt=0 field, and enables it for a positive value", async () => {
    mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("spinbutton", {
      name: "model_discovery_timeout_seconds",
    })
    const save = screen.getByRole("button", {
      name: "Save model_discovery_timeout_seconds",
    })

    // 0 violates gt=0, so Save stays disabled (no round-trip to a 422).
    await user.clear(input)
    await user.type(input, "0")
    expect(save).toBeDisabled()

    // A positive value is accepted.
    await user.clear(input)
    await user.type(input, "5")
    expect(save).not.toBeDisabled()
  })

  it("shows a whitespace-only save as the unset value it stored", async () => {
    // Whitespace clears the field, so the box goes back to its placeholder and
    // Save disarms rather than offering to send the same null again.
    const withValue = {
      ...SETTINGS,
      config: SETTINGS.config.map((field) =>
        field.key === "vision_describe_model"
          ? { ...field, value: "ollama/qwen2-vl" }
          : field,
      ),
    }
    const fetchMock = mockApi(withValue)
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("textbox", { name: "vision_describe_model" })
    await user.clear(input)
    await user.type(input, "   ")
    await user.click(
      screen.getByRole("button", { name: "Save vision_describe_model" }),
    )

    const call = fetchMock.mock.calls.find(
      ([, init]) => (init?.method ?? "") === "PATCH",
    )
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      vision_describe_model: null,
    })

    await waitFor(() => {
      expect(input).toHaveValue("")
    })
    expect(
      screen.getByRole("button", { name: "Save vision_describe_model" }),
    ).toBeDisabled()
  })

  it("keeps an unsaved numeric edit when another operator's value arrives", async () => {
    mockApiMovingTo(SETTINGS, MOVED_SETTINGS)
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("spinbutton", {
      name: "model_cache_ttl_seconds",
    })
    await user.clear(input)
    await user.type(input, "60")

    // Any save on the page writes the whole payload back, so the other
    // operator's 900 reaches a field this one is still typing in.
    await user.click(screen.getByRole("switch", { name: "model_discovery" }))
    await waitFor(() => {
      expect(
        screen.getByRole("switch", { name: "model_discovery" }),
      ).toHaveAttribute("aria-checked", "false")
    })

    expect(input).toHaveValue(60)
  })

  it("keeps an unsaved text edit when another operator's value arrives", async () => {
    mockApiMovingTo(SETTINGS, MOVED_SETTINGS)
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    const input = screen.getByRole("textbox", { name: "vision_describe_model" })
    await user.type(input, "ollama/llama-vision")

    await user.click(screen.getByRole("switch", { name: "model_discovery" }))
    await waitFor(() => {
      expect(
        screen.getByRole("switch", { name: "model_discovery" }),
      ).toHaveAttribute("aria-checked", "false")
    })

    expect(input).toHaveValue("ollama/llama-vision")
  })

  it("follows the server on a field with no unsaved edit", async () => {
    mockApiMovingTo(SETTINGS, MOVED_SETTINGS)
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.click(screen.getByRole("switch", { name: "model_discovery" }))

    await waitFor(() => {
      expect(
        screen.getByRole("spinbutton", { name: "model_cache_ttl_seconds" }),
      ).toHaveValue(900)
    })
    expect(
      screen.getByRole("textbox", { name: "vision_describe_model" }),
    ).toHaveValue("ollama/qwen2-vl")
  })

  it("shows an empty state when nothing matches the search", async () => {
    mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.type(
      screen.getByRole("searchbox", { name: "Filter gateway settings" }),
      "zzzznomatch",
    )
    expect(
      screen.getByText("No settings match your search."),
    ).toBeInTheDocument()
  })

  it("filters fields by fuzzy search, including a subsequence of the key", async () => {
    mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    // Both a startup-only and a settable field are visible up front.
    expect(screen.getByText("host")).toBeInTheDocument()
    expect(screen.getByText("model_cache_ttl_seconds")).toBeInTheDocument()

    // A fuzzy subsequence of the key still matches; unrelated fields drop out.
    await user.type(
      screen.getByRole("searchbox", { name: "Filter gateway settings" }),
      "mctts",
    )
    expect(screen.getByText("model_cache_ttl_seconds")).toBeInTheDocument()
    expect(screen.queryByText("host")).toBeNull()
  })

  it("limits the list to settable fields when 'Settable only' is checked", async () => {
    mockApi()
    const user = userEvent.setup()

    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)

    await user.click(screen.getByRole("checkbox", { name: "Settable only" }))

    // Startup-only fields drop out; settable ones remain.
    expect(screen.queryByText("host")).toBeNull()
    expect(screen.queryByText("budget_strategy")).toBeNull()
    expect(screen.getByText("model_cache_ttl_seconds")).toBeInTheDocument()
  })

  it("drops its filters for a setting the sidebar's search opens", async () => {
    mockApi()
    const user = userEvent.setup()
    renderWithClient(<SettingsPage />)
    await screen.findByText(/Version 1.2.3/)
    await user.click(screen.getByRole("checkbox", { name: "Settable only" }))
    expect(screen.queryByText("host")).toBeNull()

    act(() => revealSetting(document.body, "host"))
    expect(screen.getByText("host")).toBeInTheDocument()
  })
})
