import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { formatDateTimeMinutes } from "@/shared/helpers/format"
import {
  type GatewayOptions,
  mockGateway,
  renderWithGateway,
  setNarrowWindow,
  WORKSPACE,
} from "@/tests/firstRun"
import { FirstRunPage } from "./FirstRunPage"

vi.mock("@/features/onboarding/setupTransition", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/features/onboarding/setupTransition")
  >()),
  useLandingTransition: (_face: unknown, landed: boolean) => landed,
}))

async function renderPage(
  options: GatewayOptions = {},
  { hasProvider = false, platformConnect = true } = {},
) {
  const gateway = mockGateway(options)
  const onFinish = vi.fn()
  const onOwnKeysLater = vi.fn()
  await renderWithGateway(
    <FirstRunPage
      workspaceId={WORKSPACE}
      hasProvider={hasProvider}
      onFinish={onFinish}
      onOwnKeysLater={onOwnKeysLater}
    />,
    { platformConnect },
  )
  return Object.assign(gateway, { onFinish, onOwnKeysLater })
}

const posts = (gateway: ReturnType<typeof mockGateway>) =>
  gateway.calls.filter((call) => !call.startsWith("GET "))

beforeEach(() => {
  setNarrowWindow(false)
})

afterEach(() => {
  vi.restoreAllMocks()
  localStorage.clear()
  sessionStorage.clear()
})

describe("the welcome", () => {
  it("starts on the workspace's own name and keeps it with Continue alone", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()

    const field = await screen.findByLabelText("Workspace name")
    expect(field).toHaveValue("Default workspace")
    await user.click(screen.getByRole("button", { name: "Continue" }))

    expect(
      await screen.findByRole("heading", {
        name: "200 open-weight models. One key.",
      }),
    ).toBeInTheDocument()
    expect(posts(gateway)).toEqual([])
  })

  it("renames the workspace before it moves on", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()

    const field = await screen.findByLabelText("Workspace name")
    await user.clear(field)
    await user.type(field, "  Platform team ")
    await user.click(screen.getByRole("button", { name: "Continue" }))

    await screen.findByRole("heading", {
      name: "200 open-weight models. One key.",
    })
    expect(gateway.bodies[`PATCH /workspaces/${WORKSPACE}`]).toEqual({
      name: "Platform team",
    })
  })

  it("says why a name was refused and stays", async () => {
    const user = userEvent.setup()
    await renderPage({ renameStatus: 409 })

    const field = await screen.findByLabelText("Workspace name")
    await user.clear(field)
    await user.type(field, "Taken")
    await user.click(screen.getByRole("button", { name: "Continue" }))

    expect(await screen.findByText(/Name taken/)).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { name: "Welcome to Otari" }),
    ).toBeInTheDocument()
  })

  it("cannot continue with an empty name", async () => {
    const user = userEvent.setup()
    await renderPage()

    await user.clear(await screen.findByLabelText("Workspace name"))

    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled()
  })
})

async function toModels(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: "Continue" }))
  await screen.findByRole("heading", {
    name: "200 open-weight models. One key.",
  })
}

describe("connecting models", () => {
  it("sends nothing to otari.ai until Connect is pressed", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()
    await toModels(user)

    expect(screen.queryByText(/of credit/)).not.toBeInTheDocument()
    expect(posts(gateway)).toEqual([])

    await user.click(screen.getByRole("button", { name: "Connect otari.ai" }))
    await waitFor(() =>
      expect(gateway.calls).toContain("POST /platform/connect"),
    )
  })

  it("says when otari.ai cannot be reached, and stays where it is", async () => {
    const user = userEvent.setup()
    vi.spyOn(window, "open").mockReturnValue(null)
    await renderPage({ connectStartStatus: 502 })
    await toModels(user)

    await user.click(screen.getByRole("button", { name: "Connect otari.ai" }))

    expect(await screen.findByText(/could not be reached/)).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { name: "200 open-weight models. One key." }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Connect otari.ai" }),
    ).toBeEnabled()
  })

  it("shows the code to approve, the time left, and lets the wait be cancelled", async () => {
    const user = userEvent.setup()
    vi.spyOn(window, "open").mockReturnValue(null)
    const gateway = await renderPage()
    await toModels(user)

    await user.click(screen.getByRole("button", { name: "Connect otari.ai" }))

    expect(
      await screen.findByRole("heading", {
        name: "Approve this gateway on otari.ai",
      }),
    ).toBeInTheDocument()
    expect(screen.getByText("BCDF-GHJK")).toBeInTheDocument()
    expect(screen.getByText("15 min left")).toBeInTheDocument()
    expect(screen.getByText("Awaiting approval")).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Reopen otari.ai" }),
    ).toHaveAttribute("href", "https://otari.test/connect?code=BCDF")

    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() =>
      expect(gateway.calls).toContain("DELETE /platform/connect"),
    )
    expect(
      await screen.findByRole("heading", {
        name: "200 open-weight models. One key.",
      }),
    ).toBeInTheDocument()
  })

  it("names what arrived, counted from the models the gateway received", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      vi.spyOn(window, "open").mockReturnValue(null)
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
      await renderPage({
        connectStatuses: [
          { status: "idle" },
          {
            status: "pending",
            user_code: "BCDF-GHJK",
            verification_uri_complete: "https://otari.test/connect",
            expires_in: 600,
          },
          { status: "connected" },
        ],
        connectedModels: [
          { model: "alibaba/qwen3-30b-a3b", vendor: "Alibaba" },
          { model: "qwen3-embedding-8b", vendor: "Alibaba" },
          { model: "deepseek-v3.1", vendor: "DeepSeek" },
          // Withheld until priced: not ready to call, so not counted.
          { model: "kimi-k2.5", vendor: "Moonshot AI", enabled: false },
        ],
      })
      await toModels(user)
      await user.click(screen.getByRole("button", { name: "Connect otari.ai" }))
      await vi.advanceTimersByTimeAsync(3_000)
      await vi.advanceTimersByTimeAsync(3_000)

      expect(
        await screen.findByRole(
          "heading",
          { name: "otari.ai is connected" },
          { timeout: 5_000 },
        ),
      ).toBeInTheDocument()
      const lanes = screen.getByRole("region", {
        name: "Models on this gateway",
      })
      expect(await within(lanes).findByText("Alibaba")).toBeInTheDocument()
      expect(within(lanes).getByText("qwen3-30b-a3b")).toBeInTheDocument()
      expect(within(lanes).queryByText("Moonshot AI")).toBeNull()
      expect(lanes).toHaveTextContent("Ready on this gateway")
      expect(lanes).toHaveTextContent("3 models")

      await user.click(
        screen.getByRole("button", { name: "Send your first request" }),
      )
      expect(
        await screen.findByRole("heading", {
          name: "What will you use Otari for?",
        }),
      ).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("says the model list could not be read, and reads it again", async () => {
    vi.spyOn(window, "open").mockReturnValue(null)
    const user = userEvent.setup()
    await renderPage({
      connectStatuses: [{ status: "idle" }, { status: "connected" }],
      connectedModels: [{ model: "deepseek-v3.1", vendor: "DeepSeek" }],
      connectedModelsStatuses: [500, 200],
    })
    await toModels(user)
    await user.click(screen.getByRole("button", { name: "Connect otari.ai" }))

    const lanes = await screen.findByRole(
      "region",
      { name: "Models on this gateway" },
      { timeout: 5_000 },
    )
    expect(await within(lanes).findByRole("alert")).toHaveTextContent("Down")
    expect(lanes).not.toHaveTextContent("No models yet.")
    expect(lanes).not.toHaveTextContent("Ready on this gateway")

    await user.click(within(lanes).getByRole("button", { name: "Try again" }))

    expect(await within(lanes).findByText("DeepSeek")).toBeInTheDocument()
    expect(lanes).toHaveTextContent("1 model")
    expect(within(lanes).queryByRole("alert")).toBeNull()
  })

  it("offers only the provider key where the deployment has no otari.ai to connect", async () => {
    const user = userEvent.setup()
    await renderPage({}, { platformConnect: false })

    await user.click(await screen.findByRole("button", { name: "Continue" }))

    expect(
      await screen.findByRole("heading", { name: "Add your provider key" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Connect otari.ai" }),
    ).toBeNull()
  })
})

async function toOwnKey(user: ReturnType<typeof userEvent.setup>) {
  await toModels(user)
  await user.click(
    screen.getByRole("button", { name: "No, I'll bring my own keys" }),
  )
  await screen.findByRole("heading", { name: "Add your provider key" })
}

describe("adding a provider key", () => {
  it("needs a key, then stores it on this gateway and goes on to the fork", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()
    await toOwnKey(user)

    expect(screen.getByText("Stored on this gateway only.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Add provider" })).toBeDisabled()
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))

    expect(
      await screen.findByRole("heading", {
        name: "What will you use Otari for?",
      }),
    ).toBeInTheDocument()
    expect(gateway.bodies["POST /hosted-providers"]).toMatchObject({
      provider: "openai",
      api_key: "local-key",
    })
  })

  it("adds the provider once however fast the button is pressed", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    const add = screen.getByRole("button", { name: "Add provider" })

    await user.dblClick(add)
    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(
      gateway.calls.filter((call) => call === "POST /hosted-providers"),
    ).toHaveLength(1)
  })

  it("turns default pricing on before the provider is added, so its models are priced", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage({
      settings: { require_pricing: true, default_pricing: false },
    })
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))
    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(gateway.bodies["PATCH /settings"]).toEqual({ default_pricing: true })
    expect(gateway.calls.indexOf("PATCH /settings")).toBeLessThan(
      gateway.calls.indexOf("POST /hosted-providers"),
    )
  })

  it.each([
    [
      "default pricing is already on",
      { require_pricing: true, default_pricing: true },
    ],
    [
      "pricing is not required",
      { require_pricing: false, default_pricing: false },
    ],
  ])("leaves the settings alone when %s", async (_case, settings) => {
    const user = userEvent.setup()
    const gateway = await renderPage({ settings })
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))
    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(gateway.calls).not.toContain("PATCH /settings")
  })

  it("lets the operator leave without a provider, and says what that costs", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage()
    await toOwnKey(user)

    expect(
      screen.getByText(
        "Your gateway answers no requests until it has a provider. Activity shows how to add one.",
      ),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "I'll do this later" }))

    expect(gateway.onOwnKeysLater).toHaveBeenCalledOnce()
    expect(posts(gateway)).toEqual([])
  })

  it("goes back a step at a time", async () => {
    const user = userEvent.setup()
    await renderPage()
    await toOwnKey(user)

    await user.click(screen.getByRole("button", { name: "Back" }))
    expect(
      await screen.findByRole("heading", {
        name: "200 open-weight models. One key.",
      }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Back" }))
    expect(
      await screen.findByRole("heading", { name: "Welcome to Otari" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull()
  })
})

describe("the fork and the send step", () => {
  it("shows the product path's command with this gateway's address and the first model", async () => {
    const user = userEvent.setup()
    await renderPage({ hosted: ["openai"] }, { hasProvider: true })

    await user.click(await screen.findByText("Use Otari in my product"))

    const command = await screen.findByRole("region", { name: "Command" })
    expect(command).toHaveTextContent("curl")
    expect(command).toHaveTextContent("openai/gpt-4o-mini")
    expect(command).toHaveTextContent(`${window.location.origin}/api/v1`)
    expect(
      screen.getByText(/Listening for a request with the key ending/),
    ).toBeInTheDocument()
  })

  it("says the expiry its key comes back with, and the deployment's key lifetime limit", async () => {
    // A date other than the limit from now, as a rotated key keeps its own: the guide says the key's date.
    const expiresAt = "2027-01-02T03:04:00.000Z"
    const user = userEvent.setup()
    await renderPage(
      { hosted: ["openai"], keyLifetimeDays: 30, keyExpiresAt: expiresAt },
      { hasProvider: true },
    )

    await user.click(await screen.findByText("Use Otari in my product"))

    expect(
      await screen.findByText(
        `It expires on ${formatDateTimeMinutes(expiresAt)}. This deployment lets a new key live at most 30 days.`,
        { exact: false },
      ),
    ).toBeVisible()
  })

  it("says nothing of an expiry for a key that never expires", async () => {
    const user = userEvent.setup()
    await renderPage({ hosted: ["openai"] }, { hasProvider: true })

    await user.click(await screen.findByText("Use Otari in my product"))

    expect(
      await screen.findByText(/^The copy includes your key\./),
    ).toBeVisible()
    expect(screen.queryByText(/It expires on/)).toBeNull()
  })

  it("has no way back from the fork once the provider is in", async () => {
    await renderPage({ hosted: ["openai"] }, { hasProvider: true })

    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(screen.queryByRole("button", { name: "Back" })).toBeNull()
    expect(screen.getByRole("img", { name: "Step 3 of 4" })).toBeInTheDocument()
  })

  it("fills every dot on It worked, with no credit cell and a cost only when one is known", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage(
      { hosted: ["openai"] },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my product"))
    await screen.findByRole("region", { name: "Command" })

    await act(async () => {
      gateway.setActivation({
        status: "activated",
        experience_eligible: false,
        dismissed: false,
        issued_key: null,
        latest_attempt: null,
        activation_attempt: {
          occurred_at: new Date().toISOString(),
          request_id: "r1",
          status: "success",
          model: "openai/gpt-4o-mini",
          latency_ms: 120,
          cost_usd: null,
        },
      })
    })

    expect(
      await screen.findByRole(
        "heading",
        { name: "It worked" },
        { timeout: 8_000 },
      ),
    ).toBeInTheDocument()
    expect(screen.getByText("Latency")).toBeInTheDocument()
    expect(screen.queryByText("Cost")).toBeNull()
    expect(screen.queryByText(/credit/i)).toBeNull()
    expect(
      screen.getByRole("img", { name: "All 4 steps done" }),
    ).toBeInTheDocument()
  }, 15_000)

  it("opens the coding-agent path on OpenCode, with each step's code in one panel and the wait as its last row", async () => {
    const user = userEvent.setup()
    await renderPage(
      {
        hosted: ["openai"],
        models: ["openai/gpt-4o-mini", "openai/gpt-5-codex"],
      },
      { hasProvider: true },
    )

    await user.click(await screen.findByText("Use Otari in my coding agent"))

    expect(
      await screen.findByRole("heading", {
        name: "Point your coding tool at Otari",
      }),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "OpenCode" })).toHaveAttribute(
      "aria-pressed",
      "true",
    )
    expect(screen.getByRole("button", { name: "Codex" })).toBeInTheDocument()
    expect(
      await screen.findByText(/Listening for OpenCode on the key ending/),
    ).toBeInTheDocument()
    expect(
      screen.getAllByRole("button", { name: /^Copy / }).length,
    ).toBeGreaterThan(0)
    const summary = await screen.findByRole("region", {
      name: "OpenCode model summary",
    })
    expect(summary).toHaveTextContent("openai/gpt-5-codex")
    expect(summary).not.toHaveTextContent("$0")
    await user.click(screen.getByRole("button", { name: "Codex" }))
    expect(summary).not.toBeInTheDocument()
  })

  it("offers one brew command and an agent prompt when the otari CLI is registered", async () => {
    const user = userEvent.setup()
    await renderPage(
      { hosted: ["openai"], cliSetup: true },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    expect(
      await screen.findByRole("heading", {
        name: "Connect your coding tool to Otari",
      }),
    ).toBeInTheDocument()
    const command = within(
      await screen.findByRole("region", { name: "Command" }),
    )
    expect(
      command.getByText(/brew install mozilla-ai\/tap\/otari && otari setup/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "OpenCode" })).toBeNull()
    expect(screen.queryByText("Your API key")).toBeNull()
    // Only macOS has a Keychain, so the promise is not the Keychain alone.
    expect(screen.getByText(/The key never appears here/)).toHaveTextContent(
      "stores it on this machine (in the Keychain on macOS)",
    )

    await user.selectOptions(
      screen.getByRole("combobox", { name: "Version" }),
      "prompt",
    )
    expect(
      screen.getByText(/Set me up on Otari: install the otari CLI with brew/),
    ).toBeInTheDocument()

    await user.click(
      screen.getByRole("button", { name: "Set up with an API key instead" }),
    )
    expect(
      await screen.findByRole("heading", {
        name: "Point your coding tool at Otari",
      }),
    ).toBeInTheDocument()
  })

  it("makes no API key on the otari CLI path until the key setup is chosen", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage(
      { hosted: ["openai"], cliSetup: true },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my coding agent"))
    await screen.findByRole("heading", {
      name: "Connect your coding tool to Otari",
    })
    const mints = () =>
      gateway.calls.filter((call) => call.endsWith("/activation/key"))
    expect(mints()).toEqual([])

    await user.click(
      screen.getByRole("button", { name: "Set up with an API key instead" }),
    )
    await waitFor(() => expect(mints()).toHaveLength(1))
  })

  it("shows neither setup while it is unknown whether the otari CLI is registered", async () => {
    const user = userEvent.setup()
    await renderPage(
      { hosted: ["openai"], cliSetupPending: true },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    await waitFor(() =>
      expect(screen.queryByText("What will you use Otari for?")).toBeNull(),
    )
    expect(screen.queryByText("Your API key")).toBeNull()
    expect(screen.queryByText(/brew install/)).toBeNull()
  })

  it("keeps the API key setup when the otari CLI is not registered", async () => {
    const user = userEvent.setup()
    await renderPage({ hosted: ["openai"] }, { hasProvider: true })
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    expect(
      await screen.findByRole("heading", {
        name: "Point your coding tool at Otari",
      }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/brew install/)).toBeNull()
  })

  it("names the Codex profile the way the hosted recipe writes it", async () => {
    const user = userEvent.setup()
    await renderPage(
      { hosted: ["openai"], models: ["openai/gpt-5-codex"] },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    await user.click(await screen.findByRole("button", { name: "Codex" }))

    expect(await screen.findByText(/otari\.config\.toml/)).toBeInTheDocument()
    expect(screen.getByText(/codex --profile otari/)).toBeInTheDocument()
  })

  it("says there is no model to call, instead of a command with a placeholder in it", async () => {
    await renderPage({ hosted: ["openai"], models: [] }, { hasProvider: true })

    expect(
      await screen.findByRole("heading", { name: "No model to call yet" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("region", { name: "Command" })).toBeNull()
    expect(screen.queryByText(/your-model/)).toBeNull()
    expect(screen.getByRole("button", { name: "Check again" })).toBeEnabled()
  })

  it.each([
    ["to an operator who was not added to it", { isInherited: true }],
    ["from the memberships alone", { sendsOnlyMemberships: true }],
  ])("names the workspace %s", async (_case, options) => {
    await renderPage(
      {
        hosted: ["openai"],
        models: [],
        workspaceName: "Research",
        ...options,
      },
      { hasProvider: true },
    )

    expect(
      await screen.findByText(/lists no model for Research/),
    ).toBeInTheDocument()
  })
})

describe("a provider that needs no API key", () => {
  it("is added without an empty api_key in the request", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage({ requiresApiKey: false })
    await toOwnKey(user)

    await user.click(
      await screen.findByRole("button", { name: "Add provider" }),
    )
    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(gateway.bodies["POST /hosted-providers"]).not.toHaveProperty(
      "api_key",
    )
  })
})

describe("default pricing during the first add", () => {
  const fresh = { require_pricing: true, default_pricing: false }

  it("puts the switch back when the provider is refused", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage({
      settings: fresh,
      createProviderStatus: 422,
    })
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))

    expect(await screen.findByText(/Refused/)).toBeInTheDocument()
    const patches = gateway.calls.filter((call) => call === "PATCH /settings")
    expect(patches).toHaveLength(2)
    expect(gateway.bodies["PATCH /settings"]).toEqual({
      default_pricing: false,
    })
  })

  it("stops with the error, and changes nothing, when the settings cannot be read", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage({ settingsStatus: 500 })
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))

    expect(await screen.findByText(/Down/)).toBeInTheDocument()
    expect(gateway.calls).not.toContain("PATCH /settings")
    expect(gateway.calls).not.toContain("POST /hosted-providers")
  })

  it("says on the next screen that it turned the switch on", async () => {
    const user = userEvent.setup()
    await renderPage({ settings: fresh })
    await toOwnKey(user)
    await user.type(screen.getByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))
    await screen.findByRole("heading", { name: "What will you use Otari for?" })

    expect(screen.getByText(/Default pricing is on/)).toBeInTheDocument()
  })
})

describe("the workspace rename", () => {
  it("is not asked when the organization has several workspaces and this one carries the default name", async () => {
    const gateway = await renderPage({
      workspaces: [
        { id: WORKSPACE, name: "Default workspace" },
        { id: "55555555-5555-5555-5555-555555555555", name: "Other" },
      ],
    })

    expect(
      await screen.findByRole("heading", {
        name: "200 open-weight models. One key.",
      }),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText("Workspace name")).toBeNull()
    expect(posts(gateway)).toEqual([])
  })
})

describe("the key on the request step", () => {
  const issued = {
    key_id: "88888888-8888-8888-8888-888888888888",
    key_prefix: "gw-first-r",
    key_suffix: "-key",
    key_name: "Setup guide",
    created_at: "2026-01-01T00:00:00+00:00",
  }

  it("keeps the minted key when switching it to any user fails", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage(
      { hosted: ["openai"], keySwitchStatus: 500 },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my product"))

    const command = await screen.findByRole("region", { name: "Command" })
    await waitFor(() =>
      expect(command).toHaveTextContent("export OTARI_API_KEY='gw-first-r"),
    )
    expect(gateway.calls).toContain(
      `POST /workspaces/${WORKSPACE}/activation/key`,
    )
    expect(gateway.calls).toContain(
      "PATCH /organizations/me/keys/88888888-8888-8888-8888-888888888888",
    )
  })

  it("says so when a coding tool's key cannot be switched to any user", async () => {
    const user = userEvent.setup()
    await renderPage(
      { hosted: ["openai"], keySwitchStatus: 500 },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    expect(await screen.findByText("Down")).toBeInTheDocument()
  })

  it("lights the key line again once a new key replaces the one already set", async () => {
    const user = userEvent.setup()
    await renderPage(
      {
        hosted: ["openai"],
        ownKeys: [
          {
            ...issued,
            workspace_id: WORKSPACE,
            is_active: true,
            expires_at: null,
            scopes: ["inference:run"],
            allowed_models: null,
            reject_user_mismatch: false,
          },
        ],
      },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my product"))
    await user.selectOptions(
      await screen.findByRole("combobox", { name: "Language" }),
      "agent-prompt",
    )
    await user.click(screen.getByRole("button", { name: "It's set" }))
    await user.click(screen.getByRole("button", { name: "Show it again" }))
    await user.click(screen.getByRole("button", { name: "Use a new API key" }))
    await user.click(screen.getByRole("button", { name: /Replace it|Make it/ }))

    expect(
      await screen.findByRole("button", { name: "Copy key line" }),
    ).toBeEnabled()
    expect(screen.queryByRole("button", { name: "Copy prompt" })).toBeNull()
    expect(screen.getByText("After the key line")).toBeInTheDocument()
  })

  it("does not mint a key because a later visit opened on the request step", async () => {
    localStorage.setItem(`otari.firstRequest.source.${WORKSPACE}`, "code")
    const gateway = await renderPage(
      { hosted: ["openai"] },
      { hasProvider: true },
    )

    expect(
      await screen.findByRole("button", { name: "Create API key" }),
    ).toBeInTheDocument()
    expect(gateway.calls).not.toContain(
      `POST /workspaces/${WORKSPACE}/activation/key`,
    )
  })

  it("mints it when this visit chose the source", async () => {
    const user = userEvent.setup()
    const gateway = await renderPage(
      { hosted: ["openai"] },
      { hasProvider: true },
    )
    await user.click(await screen.findByText("Use Otari in my product"))

    await waitFor(() =>
      expect(gateway.calls).toContain(
        `POST /workspaces/${WORKSPACE}/activation/key`,
      ),
    )
  })

  it("hands the dashboard back when the workspace was already activated before a step showed", async () => {
    const gateway = await renderPage(
      {
        hosted: ["openai"],
        activation: {
          status: "activated",
          experience_eligible: false,
          dismissed: false,
          issued_key: issued,
          latest_attempt: null,
          activation_attempt: {
            occurred_at: new Date().toISOString(),
            request_id: "r1",
            status: "success",
            model: "openai/gpt-4o-mini",
            latency_ms: 120,
            cost_usd: null,
          },
        } as never,
      },
      { hasProvider: true },
    )

    await waitFor(() => expect(gateway.onFinish).toHaveBeenCalled())
  })

  it("opens the keys page in a new tab, leaving this page where it is", async () => {
    const user = userEvent.setup()
    await renderPage({ hosted: ["openai"] }, { hasProvider: true })
    await user.click(await screen.findByText("Use Otari in my coding agent"))

    const link = await screen.findByRole("link", { name: "API keys" })

    expect(link).toHaveAttribute("target", "_blank")
  })
})
