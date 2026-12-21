import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type {
  OrgProviderKey,
  ProviderFilterPreview,
  WorkspaceHostedProvider,
  WorkspaceProviderKeyOverride,
} from "@/client"
import { InferenceAccessSection } from "@/features/workspaces/access/InferenceAccessSection"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  orgProviderKey,
  workspaceHostedProvider,
  workspaceProviderKeyOverride,
} from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

const WORKSPACE = "44444444-4444-4444-4444-444444444444"
const OPENAI_KEY = "66666666-6666-6666-6666-666666666666"
const ANTHROPIC_KEY = "77777777-7777-7777-7777-777777777777"
const SECOND_OPENAI_KEY = "88888888-8888-8888-8888-888888888888"

interface Request {
  url: string
  method: string
  body: unknown
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(
  opts: {
    keys?: OrgProviderKey[]
    overrides?: WorkspaceProviderKeyOverride[]
    hosted?: WorkspaceHostedProvider[]
    /** Catalog ids, as `/models` spells them: `provider:model`. */
    catalog?: string[]
    /** A refusal for whichever write matches, for the error paths. */
    writeRefusal?: { method: string; status: number; detail: string }
    /** A refusal for the organization's own key list. */
    keysRefusal?: { status: number; detail: string }
    /** A refusal for the model catalog the suggestions come from. */
    catalogRefusal?: { status: number; detail: string }
    /** Whether the workspace requires zero data retention. */
    requireZeroRetention?: boolean
    /** The data locations the workspace accepts; null for any. */
    allowedDataLocations?: string[] | null
    /** The workspace's hosted providers never answer, or answer with this refusal. */
    hostedRead?: "pending" | { status: number; detail: string }
    /** How many policy writes are refused before one is stored. */
    policyWriteRefusals?: number
    /** A change another manager stores right after the page first reads the policy. */
    policyChangedAfterRead?: { require_zero_data_retention: boolean }
    /** A refusal for the workspace's provider policy. */
    policyRefusal?: { status: number; detail: string }
    /** The workspace's stored provider and model maker filter lists. */
    filters?: {
      allowed_providers?: string[] | null
      blocked_providers?: string[]
      allowed_vendors?: string[] | null
      blocked_vendors?: string[]
    }
    /** What the filter preview answers, whatever the draft. */
    preview?: ProviderFilterPreview
  } = {},
) {
  const keys = opts.keys ?? [orgProviderKey()]
  const overrides = opts.overrides ?? [workspaceProviderKeyOverride()]
  const hosted = opts.hosted ?? []
  const catalog = opts.catalog ?? []
  const requests: Request[] = []
  let policy = {
    require_zero_data_retention: opts.requireZeroRetention ?? false,
    allowed_data_locations: opts.allowedDataLocations ?? null,
  }
  const orgFilters = {
    allowed_providers: null as string[] | null,
    blocked_providers: [] as string[],
    allowed_vendors: null as string[] | null,
    blocked_vendors: [] as string[],
    ...opts.filters,
  }
  let policyWriteRefusals = opts.policyWriteRefusals ?? 0

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    // Read-only counting, kept out of the writes the tests below assert on.
    if (url.includes("/catalog/provider-filters/preview")) {
      return jsonResponse(
        opts.preview ?? {
          total_models: 0,
          kept_models: 0,
          providers: [],
          vendors: [],
        },
      )
    }
    requests.push({ url, method, body })

    if (opts.writeRefusal && method === opts.writeRefusal.method) {
      return jsonResponse(
        { detail: opts.writeRefusal.detail },
        opts.writeRefusal.status,
      )
    }
    if (url.startsWith(`${API_ROOT}/models`)) {
      if (opts.catalogRefusal) {
        return jsonResponse(
          { detail: opts.catalogRefusal.detail },
          opts.catalogRefusal.status,
        )
      }
      return jsonResponse({
        data: catalog.map((id) => ({ id, owned_by: id.split(":")[0] })),
      })
    }
    if (url.startsWith(`${API_ROOT}/catalog/models`)) {
      // The dialog reads one provider's models from the grouped catalog, each
      // as a selector; no vendor, so the name before a slash stands in.
      const provider = new URL(url, "http://localhost").searchParams.get(
        "provider",
      )
      return jsonResponse({
        models: catalog
          .filter((id) => id.startsWith(`${provider}:`))
          .map((id) => ({ selectors: [id], vendor: null })),
        count: catalog.length,
      })
    }
    if (url.includes("/organizations/me/provider-filters")) {
      if (method !== "GET") {
        return jsonResponse(orgFilters)
      }
      return jsonResponse(orgFilters)
    }
    if (url.includes("/provider-policy")) {
      if (method !== "GET") {
        if (policyWriteRefusals > 0) {
          policyWriteRefusals -= 1
          return jsonResponse({ detail: "Policy write refused" }, 400)
        }
        // Stored as the server stores it: an omitted field keeps the old one.
        policy = { ...policy, ...(body as Partial<typeof policy>) }
        return jsonResponse(policy)
      }
      if (opts.policyRefusal) {
        return jsonResponse(
          { detail: opts.policyRefusal.detail },
          opts.policyRefusal.status,
        )
      }
      const answer = jsonResponse(policy)
      if (opts.policyChangedAfterRead) {
        policy = { ...policy, ...opts.policyChangedAfterRead }
      }
      return answer
    }
    if (url.includes("/hosted-providers")) {
      if (method !== "GET") return jsonResponse(hosted[0] ?? {})
      if (opts.hostedRead === "pending") return new Promise<Response>(() => {})
      if (opts.hostedRead) {
        return jsonResponse(
          { detail: opts.hostedRead.detail },
          opts.hostedRead.status,
        )
      }
      return jsonResponse({ data: hosted })
    }
    if (url.includes(`${API_ROOT}/workspaces/`)) {
      if (method !== "GET") return jsonResponse({ message: "ok" })
      return jsonResponse({ data: overrides })
    }
    if (url.includes(`${API_ROOT}/organizations/me/provider-keys`)) {
      if (opts.keysRefusal) {
        return jsonResponse(
          { detail: opts.keysRefusal.detail },
          opts.keysRefusal.status,
        )
      }
      return jsonResponse({ data: keys, count: keys.length })
    }
    return jsonResponse({})
  })

  return requests
}

function renderSection({
  canManage = true,
  canManageOrganization = true,
}: {
  canManage?: boolean
  canManageOrganization?: boolean
} = {}) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>
        <InferenceAccessSection
          workspaceId={WORKSPACE}
          canManage={canManage}
          canManageOrganization={canManageOrganization}
        />
      </QueryClientProvider>
    </DeploymentProvider>,
    { wrapper: withRouter() },
  )
}

/** Open a key's model dialog from its row's scope control. */
async function openKeyModels(
  user: ReturnType<typeof userEvent.setup>,
  name = "openai / Production",
) {
  await user.click(
    await screen.findByRole("button", { name: new RegExp(`on ${name}$`) }),
  )
}

beforeEach(() => {
  vi.clearAllMocks()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe("InferenceAccessSection: the organization's own keys", () => {
  it("names every inherited key and says nothing is narrowed", async () => {
    mockApi()
    renderSection()

    expect(await screen.findByText("openai / Production")).toBeInTheDocument()
    expect(screen.getByText("Your key")).toBeInTheDocument()
    expect(
      screen.getByRole("button", {
        name: "Models: All on openai / Production",
      }),
    ).toBeInTheDocument()
    expect(screen.queryByText("Customized")).toBeNull()
  })

  it("shows a migrated restriction as the narrowing it is", async () => {
    mockApi({
      overrides: [
        workspaceProviderKeyOverride({
          allowed_models: ["gpt-4o", "gpt-4o-mini"],
        }),
      ],
    })
    const user = userEvent.setup()
    renderSection()

    expect(
      await screen.findByRole("button", {
        name: "Models: 2 selected on openai / Production",
      }),
    ).toBeInTheDocument()
    expect(screen.getByText("Customized")).toBeInTheDocument()
    await openKeyModels(user)
    expect(await screen.findByText("gpt-4o")).toBeInTheDocument()
    expect(screen.getByText("gpt-4o-mini")).toBeInTheDocument()
  })

  it("says a key is unreadable", async () => {
    mockApi({ overrides: [workspaceProviderKeyOverride({ usable: false })] })
    renderSection()

    expect(await screen.findByText(/Unreadable credential/)).toBeInTheDocument()
  })

  it("reads the allow-list off the row rather than asking per key", async () => {
    const requests = mockApi({
      overrides: [workspaceProviderKeyOverride({ allowed_models: ["gpt-4o"] })],
    })
    renderSection()

    await screen.findByText("openai / Production")
    expect(
      requests.filter((request) => request.url.includes("/provider-keys/")),
    ).toEqual([])
  })

  it("narrows a key to the models ticked, adding and removing to match", async () => {
    const requests = mockApi({
      catalog: ["openai:gpt-4o", "openai:gpt-4o-mini", "anthropic:claude"],
      overrides: [workspaceProviderKeyOverride({ allowed_models: ["gpt-4o"] })],
    })
    const user = userEvent.setup()
    renderSection()

    await openKeyModels(user)
    // One vendor, so its models are already open; another provider's are not offered.
    await user.click(
      await screen.findByRole("checkbox", { name: "gpt-4o-mini" }),
    )
    await user.click(screen.getByRole("checkbox", { name: "gpt-4o" }))
    expect(screen.queryByRole("checkbox", { name: "claude" })).toBeNull()
    await user.click(screen.getByRole("button", { name: "Save" }))

    await vi.waitFor(() =>
      expect(
        requests
          .filter((request) => request.method !== "GET")
          .map((request) => [request.method, request.url, request.body]),
      ).toEqual([
        [
          "POST",
          `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}/models`,
          { model: "gpt-4o-mini" },
        ],
        [
          "DELETE",
          `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}/models/gpt-4o`,
          undefined,
        ],
      ]),
    )
  })

  it("lifts a key's restriction by allowing every model again", async () => {
    const requests = mockApi({
      catalog: ["openai:gpt-4o"],
      overrides: [workspaceProviderKeyOverride({ allowed_models: ["gpt-4o"] })],
    })
    const user = userEvent.setup()
    renderSection()

    await openKeyModels(user)
    await user.click(
      await screen.findByRole("radio", {
        name: "All models, including ones added later",
      }),
    )
    await user.click(screen.getByRole("button", { name: "Save" }))

    await vi.waitFor(() =>
      expect(requests.find((request) => request.method === "DELETE")?.url).toBe(
        `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}/models/gpt-4o`,
      ),
    )
  })

  it("selects every model of one vendor at once", async () => {
    // A provider that routes to others names the vendor before the slash.
    const requests = mockApi({
      catalog: [
        "openai:deepseek-ai/DeepSeek-R1",
        "openai:deepseek-ai/DeepSeek-V3",
        "openai:meta-llama/Llama-3",
      ],
    })
    const user = userEvent.setup()
    renderSection()

    await openKeyModels(user)
    await user.click(
      await screen.findByRole("radio", { name: "Only these models" }),
    )
    // Two vendors, so each is folded until opened.
    expect(screen.queryByRole("checkbox", { name: /DeepSeek-R1/ })).toBeNull()
    await user.click(
      screen.getByRole("checkbox", { name: "All deepseek-ai models" }),
    )
    expect(screen.getByText("2 of 2")).toBeInTheDocument()
    expect(screen.getByText("0 of 1")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Save" }))

    await vi.waitFor(() =>
      expect(
        requests
          .filter((request) => request.method === "POST")
          .map((request) => request.body),
      ).toEqual([
        { model: "deepseek-ai/DeepSeek-R1" },
        { model: "deepseek-ai/DeepSeek-V3" },
      ]),
    )
  })

  it("marks a vendor with some of its models picked as partly selected", async () => {
    mockApi({
      catalog: [
        "openai:deepseek-ai/DeepSeek-R1",
        "openai:deepseek-ai/DeepSeek-V3",
        "openai:meta-llama/Llama-3",
      ],
      overrides: [
        workspaceProviderKeyOverride({
          allowed_models: ["deepseek-ai/DeepSeek-R1"],
        }),
      ],
    })
    const user = userEvent.setup()
    renderSection()

    await openKeyModels(user)
    const vendor = await screen.findByRole("checkbox", {
      name: "All deepseek-ai models",
    })
    expect(vendor).toBePartiallyChecked()
    await user.click(
      screen.getByRole("button", { name: "Show deepseek-ai models" }),
    )
    expect(
      screen.getByRole("checkbox", { name: "deepseek-ai/DeepSeek-R1" }),
    ).toBeChecked()
  })

  it("takes typed names where the catalog lists nothing for the key", async () => {
    const requests = mockApi({
      keys: [orgProviderKey({ provider: "ollama", name: "Local" })],
    })
    const user = userEvent.setup()
    renderSection()

    await openKeyModels(user, "ollama / Local")
    await user.click(
      await screen.findByRole("radio", { name: "Only these models" }),
    )
    const field = screen.getByRole("textbox", { name: "Model name" })
    await user.type(field, "ollama:llama3")
    expect(
      screen.getByText('Name the model without its "ollama:" prefix.'),
    ).toBeInTheDocument()
    await user.clear(field)
    // A colon inside a model's own name is not a provider prefix.
    // Enter adds the name; it neither saves nor closes the dialog.
    await user.type(field, "llama3:8b{Enter}")
    expect(
      screen.getByRole("button", { name: "Remove llama3:8b" }),
    ).toBeInTheDocument()
    expect(requests.filter((request) => request.method === "POST")).toEqual([])
    await user.click(screen.getByRole("button", { name: "Save" }))

    await vi.waitFor(() =>
      expect(
        requests.find((request) => request.method === "POST")?.body,
      ).toEqual({ model: "llama3:8b" }),
    )
  })

  it("switches a key off with the one flag that means it", async () => {
    const requests = mockApi()
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    )

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.url).toBe(
      `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}`,
    )
    expect(patch?.body).toEqual({ disabled: true })
  })

  it("offers no model list on a key switched off", async () => {
    // Disabling deletes the key's allow-list server-side and refuses a later
    // add, so the control goes with it rather than refusing on press.
    mockApi({ overrides: [workspaceProviderKeyOverride({ disabled: true })] })
    renderSection()

    expect(
      await screen.findByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    ).not.toBeChecked()
    expect(
      screen.queryByRole("button", { name: /^Models: .* on openai/ }),
    ).toBeNull()
  })

  it("offers to always use a key only where its provider has another", async () => {
    mockApi()
    renderSection()

    await screen.findByText("openai / Production")
    expect(
      screen.queryByRole("button", { name: "More for openai / Production" }),
    ).toBeNull()
  })

  it("pins one of a provider's keys from the row's menu", async () => {
    const requests = mockApi({
      keys: [
        orgProviderKey(),
        orgProviderKey({ id: SECOND_OPENAI_KEY, name: "Staging" }),
      ],
      overrides: [
        workspaceProviderKeyOverride(),
        workspaceProviderKeyOverride({
          org_provider_key_id: SECOND_OPENAI_KEY,
          is_effective_default: false,
        }),
      ],
    })
    const user = userEvent.setup()
    renderSection()

    // Two keys of one provider fold under its row, which opens in place.
    const group = await screen.findByRole("button", { name: /^OpenAI/ })
    expect(group).toHaveTextContent("2 keys")
    expect(group).toHaveAttribute("aria-expanded", "false")
    await user.click(group)
    await user.click(
      await screen.findByRole("button", { name: "More for openai / Staging" }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: "Always use this key" }),
    )

    const patch = requests.find((request) => request.method === "PATCH")
    expect(patch?.url).toBe(
      `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${SECOND_OPENAI_KEY}`,
    )
    expect(patch?.body).toEqual({ is_default: true })
  })

  it("resets a key by deleting its override and its allow-list", async () => {
    const requests = mockApi({
      overrides: [
        workspaceProviderKeyOverride({
          is_default: true,
          allowed_models: ["gpt-4o"],
        }),
      ],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "More for openai / Production",
      }),
    )
    await user.click(await screen.findByRole("menuitem", { name: "Reset" }))

    await vi.waitFor(() =>
      expect(
        requests
          .filter((request) => request.method === "DELETE")
          .map((request) => request.url),
      ).toEqual([
        `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}`,
        `${API_ROOT}/workspaces/${WORKSPACE}/provider-keys/${OPENAI_KEY}/models/gpt-4o`,
      ]),
    )
  })

  it("reports a refused write rather than showing it as applied", async () => {
    mockApi({
      writeRefusal: {
        method: "PATCH",
        status: 403,
        detail: "Not authorized to manage this workspace",
      },
    })
    const user = userEvent.setup()
    renderSection()

    const toggle = await screen.findByRole("switch", {
      name: "Use openai / Production in this workspace",
    })
    await user.click(toggle)

    expect(await screen.findByRole("alert")).toHaveTextContent(/Not authorized/)
    expect(toggle).toBeChecked()
  })

  it("reports a refused key list rather than naming keys by id in silence", async () => {
    mockApi({
      keysRefusal: { status: 403, detail: "Organization admins only" },
    })
    renderSection()

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Organization admins only/,
    )
  })

  it("does not ask a workspace admin for the organization's key list", async () => {
    const requests = mockApi()
    renderSection({ canManageOrganization: false })

    expect(await screen.findByText("Unknown key 66666666")).toBeInTheDocument()
    expect(
      requests.filter((request) =>
        request.url.includes("/organizations/me/provider-keys"),
      ),
    ).toEqual([])
  })

  it("names a key the organization list does not carry as unknown", async () => {
    mockApi({
      overrides: [
        workspaceProviderKeyOverride({ org_provider_key_id: ANTHROPIC_KEY }),
      ],
    })
    renderSection()

    expect(await screen.findByText("Unknown key 77777777")).toBeInTheDocument()
  })

  it("holds every control for a caller who cannot manage the workspace", async () => {
    mockApi()
    renderSection({ canManage: false, canManageOrganization: false })

    expect(
      await screen.findByRole("switch", {
        name: "Use Unknown key 66666666 in this workspace",
      }),
    ).toBeDisabled()
  })
})

describe("InferenceAccessSection: zero data retention", () => {
  it("requires it from the switch above the list", async () => {
    const requests = mockApi()
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("switch", {
        name: "Require zero data retention",
      }),
    )

    const put = requests.find((request) => request.method === "PUT")
    expect(put?.url).toBe(`${API_ROOT}/workspaces/${WORKSPACE}/provider-policy`)
    expect(put?.body).toEqual({ require_zero_data_retention: true })
  })

  it("says which sources it blocks and which are declared", async () => {
    mockApi({
      requireZeroRetention: true,
      overrides: [workspaceProviderKeyOverride({ zero_data_retention: false })],
      hosted: [workspaceHostedProvider({ zero_data_retention: true })],
    })
    renderSection()

    expect(
      await screen.findByText(/Blocked, not zero data retention/),
    ).toBeInTheDocument()
    expect(
      await screen.findByText("Billed by deployment · Zero data retention"),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("switch", { name: "Require zero data retention" }),
    ).toBeChecked()
  })

  it("offers no source while the policy cannot be read", async () => {
    // Unread is not "not required": a row offered now could be one the
    // workspace refuses.
    mockApi({
      overrides: [workspaceProviderKeyOverride({ zero_data_retention: false })],
      policyRefusal: { status: 500, detail: "policy unavailable" },
    })
    renderSection()

    expect(
      await screen.findByText(/held until this workspace's data retention/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("switch", { name: "Require zero data retention" }),
    ).toBeDisabled()
  })

  it("holds every control on a source it blocks, and none on a declared one", async () => {
    mockApi({
      requireZeroRetention: true,
      overrides: [workspaceProviderKeyOverride({ zero_data_retention: false })],
      hosted: [workspaceHostedProvider({ zero_data_retention: true })],
    })
    renderSection()

    expect(
      await screen.findByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    ).toBeDisabled()
    // A refused source serves no model, so its row says nothing about which.
    expect(
      screen.queryByRole("button", {
        name: "Models: All on openai / Production",
      }),
    ).toBeNull()
    expect(
      screen.getByRole("switch", {
        name: "Use Google Gemini in this workspace",
      }),
    ).toBeEnabled()
    expect(
      screen.getByRole("button", { name: "Models: All on Google Gemini" }),
    ).toBeEnabled()
  })

  it("holds the switch for a caller who cannot manage the workspace", async () => {
    mockApi()
    renderSection({ canManage: false })

    expect(
      await screen.findByRole("switch", {
        name: "Require zero data retention",
      }),
    ).toBeDisabled()
  })
})

describe("InferenceAccessSection: a long list", () => {
  const providers = Array.from({ length: 9 }, (_, index) => `provider-${index}`)

  it("counts what is set and offers no search under the threshold", async () => {
    mockApi({
      overrides: [],
      hosted: providers
        .slice(0, 3)
        .map((provider) => workspaceHostedProvider({ provider })),
    })
    renderSection()

    expect(await screen.findByText("3 providers")).toBeInTheDocument()
    expect(screen.queryByLabelText("Search providers")).toBeNull()
  })

  it("narrows a long list to what is switched off, then by name", async () => {
    mockApi({
      overrides: [],
      hosted: providers.map((provider, index) =>
        workspaceHostedProvider({
          provider,
          enabled: index !== 4,
          customized: index === 4,
        }),
      ),
    })
    const user = userEvent.setup()
    renderSection()

    expect(
      await screen.findByText("9 providers · 1 customized · 1 off"),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("radio", { name: "Off" }))

    expect(screen.getByText("provider-4")).toBeInTheDocument()
    expect(screen.queryByText("provider-0")).toBeNull()

    await user.click(screen.getByRole("radio", { name: "All" }))
    await user.type(screen.getByLabelText("Search providers"), "provider-7")

    expect(await screen.findByText("provider-7")).toBeInTheDocument()
    await vi.waitFor(() => expect(screen.queryByText("provider-0")).toBeNull())
  })
})

describe("InferenceAccessSection: hosted providers", () => {
  it("lists a hosted provider as billed by the deployment", async () => {
    mockApi({ overrides: [], hosted: [workspaceHostedProvider()] })
    renderSection()

    expect(await screen.findByText("Google Gemini")).toBeInTheDocument()
    expect(screen.getByText("Billed by deployment")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Models: All on Google Gemini" }),
    ).toBeInTheDocument()
  })

  it("says a hosted provider the organization's key serves is not used", async () => {
    mockApi({
      overrides: [],
      hosted: [workspaceHostedProvider({ served_by_own_key: true })],
    })
    renderSection()

    expect(
      await screen.findByText(/Not used, your key serves this provider/),
    ).toBeInTheDocument()
  })

  it("switches a hosted provider off, keeping its model list", async () => {
    const requests = mockApi({
      overrides: [],
      hosted: [workspaceHostedProvider({ models: ["gemini-2.5-pro"] })],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("switch", {
        name: "Use Google Gemini in this workspace",
      }),
    )

    const put = requests.find((request) => request.method === "PUT")
    expect(put?.url).toBe(
      `${API_ROOT}/workspaces/${WORKSPACE}/hosted-providers/gemini`,
    )
    expect(put?.body).toEqual({ enabled: false, models: ["gemini-2.5-pro"] })
  })

  it("narrows a hosted provider to the models ticked, and not before one is", async () => {
    const requests = mockApi({
      overrides: [],
      hosted: [workspaceHostedProvider()],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Models: All on Google Gemini",
      }),
    )
    await user.click(
      await screen.findByRole("radio", { name: "Only these models" }),
    )
    const save = screen.getByRole("button", { name: "Save" })
    // "Only" with nothing picked is unfinished rather than a way to block.
    expect(save).toBeDisabled()
    await user.click(screen.getByRole("checkbox", { name: "gemini-2.5-pro" }))
    await user.click(save)

    const put = requests.find((request) => request.method === "PUT")
    expect(put?.body).toEqual({ enabled: true, models: ["gemini-2.5-pro"] })
  })

  it("takes typed names where the deployment advertises no roster", async () => {
    const requests = mockApi({
      overrides: [],
      hosted: [workspaceHostedProvider({ served_models: null })],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Models: All on Google Gemini",
      }),
    )
    await user.click(
      await screen.findByRole("radio", { name: "Only these models" }),
    )
    await user.type(
      screen.getByRole("textbox", { name: "Model name" }),
      "gemini-3",
    )
    await user.click(screen.getByRole("button", { name: "Add" }))
    await user.click(screen.getByRole("button", { name: "Save" }))

    const put = requests.find((request) => request.method === "PUT")
    expect(put?.body).toEqual({ enabled: true, models: ["gemini-3"] })
  })

  it("resets a customized hosted provider", async () => {
    const requests = mockApi({
      overrides: [],
      hosted: [workspaceHostedProvider({ enabled: false, customized: true })],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", { name: "More for Google Gemini" }),
    )
    await user.click(await screen.findByRole("menuitem", { name: "Reset" }))

    const reset = requests.find((request) => request.method === "DELETE")
    expect(reset?.url).toBe(
      `${API_ROOT}/workspaces/${WORKSPACE}/hosted-providers/gemini`,
    )
  })
})

describe("InferenceAccessSection: allowed data locations", () => {
  it("limits the workspace to the locations picked", async () => {
    const requests = mockApi({ requireZeroRetention: true })
    const user = userEvent.setup()
    renderSection()

    expect(await screen.findByText(/^Any location\./)).toBeInTheDocument()
    await user.click(
      screen.getByRole("button", { name: "Change allowed data locations" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("radio", { name: "Only these locations" }),
    )
    await user.click(
      within(dialog).getByRole("combobox", { name: "Locations" }),
    )
    await user.click(
      await screen.findByRole("option", { name: /European Union/ }),
    )
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(requests.some((request) => request.method === "PUT")).toBe(true),
    )
    const put = requests.find((request) => request.method === "PUT")
    expect(put?.url).toBe(`${API_ROOT}/workspaces/${WORKSPACE}/provider-policy`)
    // The retention requirement is left out, so the stored one stands.
    expect(put?.body).toEqual({ allowed_data_locations: ["EU"] })
  })

  it("leaves a retention requirement stored since the page read it", async () => {
    const requests = mockApi({
      requireZeroRetention: false,
      policyChangedAfterRead: { require_zero_data_retention: true },
    })
    const user = userEvent.setup()
    renderSection()

    // The page read "not required"; another manager has since required it.
    expect(
      await screen.findByRole("switch", {
        name: "Require zero data retention",
      }),
    ).not.toBeChecked()
    await user.click(
      screen.getByRole("button", { name: "Change allowed data locations" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(within(dialog).getByRole("radio", { name: "No location" }))
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    const put = requests.find((request) => request.method === "PUT")
    expect(put?.body).not.toHaveProperty("require_zero_data_retention")
    // The answer is the stored policy, requirement included.
    await waitFor(() =>
      expect(
        screen.getByRole("switch", { name: "Require zero data retention" }),
      ).toBeChecked(),
    )
  })

  it("shows the saved list, and keeps a refused draft to try again", async () => {
    const requests = mockApi({ policyWriteRefusals: 1 })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Change allowed data locations",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("radio", { name: "Only these locations" }),
    )
    await user.type(
      within(dialog).getByRole("combobox", { name: "Locations" }),
      "Germ",
    )
    await user.click(await screen.findByRole("option", { name: /Germany/ }))
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    expect(
      await within(dialog).findByText("Policy write refused"),
    ).toBeInTheDocument()
    expect(within(dialog).getByText("Germany")).toBeInTheDocument()

    await user.click(within(dialog).getByRole("button", { name: "Save" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(requests.filter((request) => request.method === "PUT")).toHaveLength(
      2,
    )
    expect(await screen.findByText(/^Germany\./)).toBeInTheDocument()
  })

  it("refuses every location with No location", async () => {
    const requests = mockApi()
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Change allowed data locations",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(within(dialog).getByRole("radio", { name: "No location" }))
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(requests.some((request) => request.method === "PUT")).toBe(true),
    )
    expect(requests.find((request) => request.method === "PUT")?.body).toEqual({
      allowed_data_locations: [],
    })
    expect(await screen.findByText(/^No location\./)).toBeInTheDocument()
  })

  it("names the providers a chosen list would refuse before it is saved", async () => {
    mockApi({
      hosted: [
        workspaceHostedProvider({
          provider: "anthropic",
          data_locations: [null],
        }),
        workspaceHostedProvider({
          provider: "tokenhub",
          data_locations: ["US", "SG", "CN"],
        }),
        workspaceHostedProvider({
          provider: "mistral",
          data_locations: ["FR"],
        }),
      ],
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Change allowed data locations",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).queryByText(/will be refused/)).toBeNull()
    await user.click(
      within(dialog).getByRole("radio", { name: "Only these locations" }),
    )
    await user.type(
      within(dialog).getByRole("combobox", { name: "Locations" }),
      "European",
    )
    await user.click(
      await screen.findByRole("option", { name: /European Union/ }),
    )
    // The EU admits France, so mistral stays.
    expect(within(dialog).getByText(/will be refused/)).toHaveTextContent(
      "These providers will be refused: anthropic (not declared), tokenhub (US, SG, CN).",
    )
  })

  it("holds a restrictive save until it knows which providers it refuses", async () => {
    mockApi({ hostedRead: "pending" })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Change allowed data locations",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    // Any location refuses nothing, so it needs no check.
    expect(
      within(dialog).queryByText("Checking which providers this affects…"),
    ).toBeNull()
    await user.click(within(dialog).getByRole("radio", { name: "No location" }))
    expect(
      within(dialog).getByText("Checking which providers this affects…"),
    ).toBeInTheDocument()
    expect(within(dialog).getByRole("button", { name: "Save" })).toBeDisabled()
  })

  it("lets a restrictive save through with a warning when the providers cannot be read", async () => {
    const requests = mockApi({
      hostedRead: { status: 500, detail: "Hosted providers unavailable" },
    })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("button", {
        name: "Change allowed data locations",
      }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(within(dialog).getByRole("radio", { name: "No location" }))
    expect(
      await within(dialog).findByText(/could not be checked/),
    ).toBeInTheDocument()
    expect(within(dialog).queryByText(/will be refused/)).toBeNull()
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(
        requests.find((request) => request.method === "PUT")?.body,
      ).toEqual({ allowed_data_locations: [] }),
    )
  })

  it("marks a hosted provider the stored list refuses", async () => {
    mockApi({
      allowedDataLocations: ["EU"],
      overrides: [],
      hosted: [
        workspaceHostedProvider({
          provider: "anthropic",
          data_locations: [null],
        }),
        workspaceHostedProvider({
          provider: "tokenhub",
          data_locations: ["US", "SG"],
        }),
        workspaceHostedProvider({
          provider: "mistral",
          data_locations: ["FR"],
        }),
      ],
    })
    renderSection()

    expect(
      await screen.findByText(/Refused: location not declared/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Refused: data kept in United States, Singapore/),
    ).toBeInTheDocument()
    // mistral keeps data in France, which the EU admits.
    expect(screen.getAllByText(/Refused:/)).toHaveLength(2)
  })

  it("says the list is unknown while the policy cannot be read", async () => {
    mockApi({ policyRefusal: { status: 500, detail: "Policy unavailable" } })
    renderSection()

    expect(
      await screen.findByText(
        "Unknown until this workspace's provider policy can be read.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Change allowed data locations" }),
    ).toBeDisabled()
  })

  it("goes back to any location", async () => {
    const requests = mockApi({ allowedDataLocations: ["EU", "US"] })
    const user = userEvent.setup()
    renderSection()

    expect(
      await screen.findByText(/^European Union, United States\./),
    ).toBeInTheDocument()
    await user.click(
      screen.getByRole("button", { name: "Change allowed data locations" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("radio", { name: "Any location" }),
    )
    await user.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(requests.some((request) => request.method === "PUT")).toBe(true),
    )
    expect(requests.find((request) => request.method === "PUT")?.body).toEqual({
      allowed_data_locations: null,
    })
  })

  it("keeps the stored list when only zero data retention changes", async () => {
    const requests = mockApi({ allowedDataLocations: ["EU"] })
    const user = userEvent.setup()
    renderSection()

    await user.click(
      await screen.findByRole("switch", {
        name: "Require zero data retention",
      }),
    )
    const put = requests.find((request) => request.method === "PUT")
    expect(put?.body).toEqual({ require_zero_data_retention: true })
  })
})

describe("InferenceAccessSection: provider filters", () => {
  it("marks and holds every source the filter lists keep out", async () => {
    mockApi({
      hosted: [
        workspaceHostedProvider({ provider: "bedrock@us-east-2" }),
        workspaceHostedProvider({ provider: "together" }),
      ],
      filters: { blocked_providers: ["bedrock", "openai"] },
    })
    renderSection()

    expect(
      await screen.findByRole("switch", {
        name: "Use bedrock@us-east-2 in this workspace",
      }),
    ).toBeDisabled()
    expect(
      screen.getByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    ).toBeDisabled()
    expect(
      screen.getByRole("switch", { name: "Use Together AI in this workspace" }),
    ).toBeEnabled()
    expect(screen.getAllByText(/Blocked by organization filters/)).toHaveLength(
      2,
    )
  })

  it("keeps out every provider an allowed list leaves off", async () => {
    mockApi({
      hosted: [workspaceHostedProvider({ provider: "together" })],
      filters: { allowed_providers: ["together"] },
    })
    renderSection()

    expect(
      await screen.findByRole("switch", {
        name: "Use Together AI in this workspace",
      }),
    ).toBeEnabled()
    expect(
      screen.getByRole("switch", {
        name: "Use openai / Production in this workspace",
      }),
    ).toBeDisabled()
    expect(screen.getByText(/Not on allowed providers/)).toBeInTheDocument()
    expect(screen.queryByText(/Blocked by organization filters/)).toBeNull()
  })

  it("keeps out one key named by its slug, and not its siblings", async () => {
    mockApi({
      keys: [
        orgProviderKey({ slug: "openai-team", name: "Team" }),
        orgProviderKey({
          id: SECOND_OPENAI_KEY,
          slug: "openai-lab",
          name: "Lab",
        }),
      ],
      overrides: [
        workspaceProviderKeyOverride(),
        workspaceProviderKeyOverride({
          org_provider_key_id: SECOND_OPENAI_KEY,
        }),
      ],
      filters: { blocked_providers: ["openai-team"] },
    })
    renderSection()

    expect(
      await screen.findByRole("switch", {
        name: "Use openai-team / Team in this workspace",
      }),
    ).toBeDisabled()
    expect(
      screen.getByRole("switch", {
        name: "Use openai-lab / Lab in this workspace",
      }),
    ).toBeEnabled()
  })

  it("links provider and model maker access to organization guardrails above the providers and keys", async () => {
    mockApi()
    renderSection()

    expect(
      await screen.findByRole("heading", { name: "Provider policy" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Model & provider access" }),
    ).toHaveAttribute("href", "/organization/guardrails")
    expect(
      screen.getByRole("heading", { name: "Providers and keys" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("heading", { name: "Provider filters" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("heading", { name: "Model makers" }),
    ).not.toBeInTheDocument()
  })

  it("does not ask for organization filters when the caller cannot manage them", async () => {
    const requests = mockApi({ filters: { blocked_providers: ["openai"] } })
    renderSection({ canManageOrganization: false })

    expect(await screen.findByText("Unknown key 66666666")).toBeInTheDocument()
    expect(
      requests.some((request) =>
        request.url.includes("/organizations/me/provider-filters"),
      ),
    ).toBe(false)
  })
})
