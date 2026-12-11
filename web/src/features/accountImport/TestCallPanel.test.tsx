import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NO_COMPLETION_MESSAGE } from "@/shared/api/accountImport"
import { completionResponse, createdKey } from "@/tests/accountImport"
import { renderWithRouter } from "@/tests/router"
import {
  type ExpectedRoute,
  type TestCallKey,
  TestCallPanel,
  UPSTREAM_BILLING_MESSAGE,
} from "./TestCallPanel"

function renderPanel(
  model = "openrouter:openai/gpt-4o-mini",
  route: { openRouterKey?: string; expected?: ExpectedRoute } = {},
  testKey: TestCallKey = { kind: "created", key: createdKey() },
) {
  const onPassed = vi.fn()
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  })
  const result = renderWithRouter(
    <QueryClientProvider client={client}>
      <TestCallPanel
        testKey={testKey}
        model={model}
        onPassed={onPassed}
        {...route}
      />
    </QueryClientProvider>,
  )
  return { onPassed, result }
}

/** A refusal with the gateway's own headers on it. */
function refusal(
  status: number,
  body: unknown,
  headers: Record<string, string> = {},
) {
  return completionResponse(body, { status, headers })
}

beforeEach(() => {
  vi.clearAllMocks()
})
afterEach(() => {
  vi.restoreAllMocks()
})

describe("TestCallPanel", () => {
  it("sends one call with the new key and shows the proof", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(completionResponse())
    const { onPassed } = renderPanel()
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    expect(
      screen.getByText(
        /^openrouter:openai\/gpt-4o-mini · through OpenRouter · \d+ ms · \$0\.0004$/,
      ),
    ).toBeInTheDocument()
    expect(onPassed).toHaveBeenCalledWith("openrouter:openai/gpt-4o-mini")
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    const [url, init] = fetchSpy.mock.calls[0] ?? []
    expect(url).toBe("/api/v1/chat/completions")
    expect(init).toMatchObject({ method: "POST", credentials: "omit" })
    expect(
      (init?.headers as Record<string, string> | undefined)?.Authorization,
    ).toBe("Bearer tk-secret-prod-backend")
    expect(JSON.parse(String(init?.body))).toMatchObject({
      model: "openrouter:openai/gpt-4o-mini",
      max_tokens: 8,
      stream: false,
    })
  })

  it("labels a refused call and retries it on request", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        completionResponse(
          { error: { message: "no credits", code: "payment_required" } },
          { status: 402 },
        ),
      )
      .mockResolvedValueOnce(completionResponse())
    const user = userEvent.setup()
    const { onPassed } = renderPanel()
    expect(await screen.findByText("Test call failed")).toBeInTheDocument()
    // Nothing named who refused it, so nobody is blamed, Otari included.
    expect(
      screen.getByText("The test call failed: no credits"),
    ).toBeInTheDocument()
    // No status code: the gateway's relay status says nothing to the operator.
    expect(screen.queryByText(/HTTP/)).toBeNull()
    expect(onPassed).not.toHaveBeenCalled()
    await user.click(screen.getByRole("button", { name: "Test again" }))
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    expect(onPassed).toHaveBeenCalled()
  })

  it("gives up on a call that gets no answer, and offers to test again", async () => {
    const deadline = new AbortController()
    vi.spyOn(AbortSignal, "timeout").mockReturnValue(deadline.signal)
    vi.spyOn(globalThis, "fetch").mockImplementation(
      (_url, init) =>
        new Promise((_resolve, reject) =>
          init?.signal?.addEventListener("abort", () =>
            reject(init.signal?.reason),
          ),
        ),
    )
    renderPanel()
    expect(await screen.findByText(/^Sending a test call/)).toBeInTheDocument()
    deadline.abort(new DOMException("timed out", "TimeoutError"))
    expect(await screen.findByText("Test call failed")).toBeInTheDocument()
    expect(screen.getByText("Couldn't reach the gateway.")).toBeInTheDocument()
    expect(
      screen.getByText("Check your connection, then test again."),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("link", { name: /provider key/i }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Test again" }),
    ).toBeInTheDocument()
  })

  it("fails a 200 that carries no completion, and blames nobody for it", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("<html>Gateway</html>", {
        status: 200,
        headers: { "Content-Type": "text/html", "Otari-Provider": "openai" },
      }),
    )
    const { onPassed } = renderPanel()
    expect(await screen.findByText("Test call failed")).toBeInTheDocument()
    expect(
      screen.getByText(`The test call failed: ${NO_COMPLETION_MESSAGE}`),
    ).toBeInTheDocument()
    expect(onPassed).not.toHaveBeenCalled()
  })

  it("tells OpenRouter's credit refusal apart only on the model's only route", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(502, { error: { message: UPSTREAM_BILLING_MESSAGE } }),
    )
    renderPanel(undefined, {
      openRouterKey: "sk-or-v1-9c…9c4d",
      expected: { provider: "openrouter", isOnlyRoute: true },
    })
    expect(
      await screen.findByText(
        "OpenRouter refused the test call: key ••••9c4d is out of credit.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/\(502\)/)).toBeNull()
    const links = screen.getAllByRole("link")
    expect(links[0]).toHaveAccessibleName(/^Top up at OpenRouter/)
    expect(links[0]).toHaveAttribute(
      "href",
      "https://openrouter.ai/settings/credits",
    )
    expect(links[1]).toHaveAccessibleName("Add a provider key")
  })

  it.each([
    {
      who: "OpenRouter, the only route, when nothing named anyone",
      response: refusal(429, {}),
      model: undefined,
      expected: { provider: "openrouter", isOnlyRoute: true },
      headline: "OpenRouter is rate-limiting requests.",
      help: "Test again in a minute.",
    },
    {
      who: "the provider the gateway named on its relayed 429",
      response: refusal(
        429,
        { detail: "Too many requests" },
        {
          "Otari-Error-Code": "upstream_rate_limited",
          "Otari-Error-Provider": "anthropic",
        },
      ),
      model: "anthropic:claude-haiku-4.5",
      expected: undefined,
      headline: "Anthropic is rate-limiting requests: Too many requests",
      help: "Do what it says, or test again in a minute.",
    },
    {
      who: "no one, when nobody attributed it",
      response: refusal(
        429,
        { detail: "Too many requests" },
        { "Otari-Error-Code": "upstream_rate_limited" },
      ),
      model: undefined,
      expected: { provider: "openrouter", isOnlyRoute: false },
      headline: "The provider is rate-limiting requests: Too many requests",
      help: "Do what it says, or test again in a minute.",
    },
    {
      who: "the provider, keeping its reason for a quota refusal",
      response: refusal(
        429,
        { detail: "You exceeded your current quota." },
        {
          "Otari-Error-Code": "upstream_rate_limited",
          "Otari-Error-Provider": "openai",
        },
      ),
      model: "openai:gpt-4o-mini",
      expected: undefined,
      headline:
        "OpenAI is rate-limiting requests: You exceeded your current quota.",
      help: "Do what it says, or test again in a minute.",
    },
  ])(
    "blames a 429 on $who",
    async ({ response, model, expected, headline, help }) => {
      vi.spyOn(globalThis, "fetch").mockResolvedValue(response)
      renderPanel(model, { expected })
      expect(await screen.findByText(headline)).toBeInTheDocument()
      expect(screen.getByText(help)).toBeInTheDocument()
    },
  )

  it("does not blame OpenRouter when another route could have refused it", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(502, { error: { message: UPSTREAM_BILLING_MESSAGE } }),
    )
    renderPanel(undefined, {
      openRouterKey: "sk-or-v1-9c…9c4d",
      expected: { provider: "openrouter", isOnlyRoute: false },
    })
    expect(
      await screen.findByText(
        "A provider refused the test call: its account is out of credit or over its billing limit.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/^OpenRouter refused/)).toBeNull()
    // A prediction still guides where to look first.
    expect(
      screen.getByText(/expected to go through OpenRouter/),
    ).toBeInTheDocument()
    expect(screen.getAllByRole("link")[0]).toHaveAccessibleName(
      /^Top up at OpenRouter/,
    )
  })

  it("puts Otari's own funding refusal first, whatever the route", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(
        402,
        { detail: "No funds" },
        {
          "Otari-Error-Code": "insufficient_funds",
          "Otari-Billing-Url": "https://billing.example/top-up",
        },
      ),
    )
    renderPanel(undefined, {
      openRouterKey: "sk-or-v1-9c…9c4d",
      expected: { provider: "openrouter", isOnlyRoute: true },
    })
    expect(
      await screen.findByText(
        "Otari refused the test call: your organization has no funds for requests this deployment pays for.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Add funds" })).toHaveAttribute(
      "href",
      "https://billing.example/top-up",
    )
    expect(
      screen.queryByRole("link", { name: /Top up at OpenRouter/ }),
    ).toBeNull()
  })

  it("links Add funds only to an https address", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(402, {
        code: "insufficient_funds",
        billing_url: "javascript:alert(1)",
      }),
    )
    renderPanel()
    expect(
      await screen.findByText("Add funds, then test again."),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Add funds" })).toBeNull()
  })

  it("names another provider that refused the call, with its reason", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(
        401,
        { error: { message: "invalid api key" } },
        { "Otari-Error-Provider": "openai" },
      ),
    )
    renderPanel("openai:gpt-4o-mini")
    expect(
      await screen.findByText("OpenAI refused the test call: invalid api key"),
    ).toBeInTheDocument()
  })

  it("proves an earlier key's route through the session when no key was created", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(completionResponse())
    renderPanel(
      undefined,
      {},
      {
        kind: "existing",
        name: "prod-backend",
        workspaceId: "ws-1",
      },
    )
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    const [url, init] = fetchSpy.mock.calls[0] ?? []
    expect(url).toBe("/api/v1/playground/chat/completions?workspace_id=ws-1")
    expect(init).toMatchObject({ method: "POST", credentials: "same-origin" })
    expect(
      (init?.headers as Record<string, string> | undefined)?.Authorization,
    ).toBeUndefined()
  })

  it("explains a refusal for an unpriced model in plain words", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      refusal(
        402,
        { detail: "Model openai:gpt-4o-mini has no pricing configured" },
        { "Otari-Error-Code": "pricing_required" },
      ),
    )
    renderPanel("openai:gpt-4o-mini")
    expect(
      await screen.findByText(
        "Otari refused the test call: the model has no price yet.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Set a price for openai:gpt-4o-mini" }),
    ).toHaveAttribute(
      "href",
      "/organization/provider-keys?override=openai%3Agpt-4o-mini",
    )
  })
})
