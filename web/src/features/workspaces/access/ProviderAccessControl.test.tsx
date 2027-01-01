import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { ProviderFilterOption, ProviderFilterPreview } from "@/client"
import { ProviderAccessControl } from "@/features/workspaces/access/ProviderAccessControl"
import type { FilterScope } from "@/features/workspaces/access/providerFilterScope"
import { foldName } from "@/features/workspaces/access/providerFilters"

const PROVIDERS: ProviderFilterOption[] = [
  {
    name: "bedrock",
    display_name: "Amazon Bedrock",
    sources: ["hosted"],
    model_count: 20,
  },
  {
    name: "deepinfra",
    display_name: "Deep Infra",
    sources: ["hosted"],
    model_count: 140,
  },
  {
    name: "mistral",
    display_name: "Mistral",
    sources: ["hosted"],
    model_count: 35,
  },
  {
    name: "openai",
    display_name: "OpenAI",
    sources: ["own_key"],
    model_count: 10,
  },
]

interface Lists {
  allowed_providers: string[] | null
  blocked_providers: string[]
  allowed_vendors: string[] | null
  blocked_vendors: string[]
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

/** Each provider's models counted as its own, so a draft's count is a sum. */
function previewOf(
  body: Partial<Record<keyof Lists, string[] | null>>,
  providers: ProviderFilterOption[],
): ProviderFilterPreview {
  const allowed = body.allowed_providers?.map(foldName) ?? null
  const blocked = (body.blocked_providers ?? []).map(foldName)
  const kept = providers
    .filter(
      (option) =>
        !blocked.includes(option.name) &&
        (allowed === null || allowed.includes(option.name)),
    )
    .reduce((sum, option) => sum + option.model_count, 0)
  return {
    total_models: providers.reduce(
      (sum, option) => sum + option.model_count,
      0,
    ),
    kept_models: kept,
    providers,
    vendors: [
      { name: "Meta", model_count: 40 },
      { name: "Z.ai", model_count: 12 },
    ],
  }
}

function mockApi(
  opts: {
    version?: string
    lists?: Partial<Lists>
    providers?: ProviderFilterOption[]
    writeRefusal?: { status: number; detail: string }
    policyRefusal?: boolean
    /** The filter preview fails, for drafts naming this provider. */
    previewRefusalFor?: string
    /** The organization's lists, as a workspace's read carries them. */
    organization?: Partial<Lists>
    /** Another caller's lists, stored by the time a refused write is read back. */
    conflict?: Partial<Lists>
  } = {},
) {
  let policy: Lists = {
    allowed_providers: null,
    blocked_providers: [],
    allowed_vendors: null,
    blocked_vendors: [],
    ...opts.lists,
  }
  const writes: unknown[] = []
  const previews: unknown[] = []
  const organization: Lists = {
    allowed_providers: null,
    blocked_providers: [],
    allowed_vendors: null,
    blocked_vendors: [],
    ...opts.organization,
  }
  let policyRefusal = opts.policyRefusal ?? false
  let version = opts.version
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    if (url.includes("/catalog/provider-filters/preview")) {
      previews.push(body)
      if (
        opts.previewRefusalFor &&
        JSON.stringify(body).includes(opts.previewRefusalFor)
      ) {
        return jsonResponse({ detail: "Unavailable" }, 503)
      }
      return jsonResponse(previewOf(body, opts.providers ?? PROVIDERS))
    }
    const isWorkspace = /\/workspaces\/[^/]+\/provider-filters/.test(url)
    if (isWorkspace || url.includes("/organizations/me/provider-filters")) {
      const stored = () => ({
        ...policy,
        version,
        ...(isWorkspace
          ? { organization, blocked_hosted_providers: {}, blocked_keys: {} }
          : {}),
      })
      if (method === "PUT") {
        writes.push(body)
        if (opts.conflict) {
          policy = { ...policy, ...opts.conflict }
          version = "newer"
          return jsonResponse(
            { detail: "The filters changed. Reload before saving." },
            409,
          )
        }
        if (opts.writeRefusal) {
          return jsonResponse(
            { detail: opts.writeRefusal.detail },
            opts.writeRefusal.status,
          )
        }
        const next = body as Partial<Record<keyof Lists, string[] | null>>
        policy = {
          allowed_providers:
            "allowed_providers" in next
              ? (next.allowed_providers ?? null)
              : policy.allowed_providers,
          blocked_providers:
            "blocked_providers" in next
              ? (next.blocked_providers ?? [])
              : policy.blocked_providers,
          allowed_vendors:
            "allowed_vendors" in next
              ? (next.allowed_vendors ?? null)
              : policy.allowed_vendors,
          blocked_vendors:
            "blocked_vendors" in next
              ? (next.blocked_vendors ?? [])
              : policy.blocked_vendors,
        }
        return jsonResponse(stored())
      }
      if (policyRefusal) {
        return jsonResponse({ detail: "Unavailable" }, 503)
      }
      return jsonResponse(stored())
    }
    return jsonResponse({})
  })
  return {
    writes,
    previews,
    organization,
    healPolicy: () => {
      policyRefusal = false
    },
  }
}

function renderGuardrail({
  canManage = true,
  organizationName = "Acme",
  scope,
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } }),
}: {
  canManage?: boolean
  organizationName?: string
  scope?: FilterScope
  client?: QueryClient
} = {}) {
  return render(
    <QueryClientProvider client={client}>
      <ProviderAccessControl
        scope={scope ?? { kind: "organization", name: organizationName }}
        canManage={canManage}
      />
    </QueryClientProvider>,
  )
}

const PLATFORM: FilterScope = {
  kind: "workspace",
  workspaceId: "ws-1",
  name: "Platform",
}

async function switchMode(
  user: ReturnType<typeof userEvent.setup>,
  label: "Allow all except…" | "Only allow…",
) {
  await user.click(screen.getByRole("button", { name: /Restriction mode/ }))
  await user.click(await screen.findByRole("option", { name: label }))
}

async function confirmSwitch(user: ReturnType<typeof userEvent.setup>) {
  const dialog = await screen.findByRole("alertdialog", {
    name: "Switch mode and clear your lists?",
  })
  await user.click(
    within(dialog).getByRole("button", { name: "Clear and switch" }),
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("ProviderAccessControl: the section", () => {
  it("shows the subtitle and blocked lists by default", async () => {
    mockApi({ lists: { blocked_providers: ["bedrock"] } })
    renderGuardrail()

    expect(
      screen.getByText(
        "Control which model providers and model makers your organization can use.",
      ),
    ).toBeInTheDocument()
    const blocked = await screen.findByRole("list", {
      name: "Blocked Providers",
    })
    expect(
      await within(blocked).findByText("Amazon Bedrock"),
    ).toBeInTheDocument()
    expect(screen.getByText("Blocked Model Makers")).toBeInTheDocument()
    expect(screen.queryByText("Allowed Providers")).not.toBeInTheDocument()
    expect(screen.queryByText("Allowed Model Makers")).not.toBeInTheDocument()
  })

  it("starts on only allow when an allowed list is stored", async () => {
    mockApi({ lists: { allowed_providers: ["mistral"] } })
    renderGuardrail()

    const allowed = await screen.findByRole("list", {
      name: "Allowed Providers",
    })
    expect(await within(allowed).findByText("Mistral AI")).toBeInTheDocument()
    expect(screen.getByText("Allowed Model Makers")).toBeInTheDocument()
    expect(screen.queryByText("Blocked Providers")).not.toBeInTheDocument()
    expect(screen.queryByText("Blocked Model Makers")).not.toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Restriction mode/ }),
    ).toHaveTextContent("Only allow…")
  })

  it("shows both sides of a mixed policy and preserves other restrictions on removal", async () => {
    const api = mockApi({
      version: "version-a",
      lists: { allowed_vendors: ["meta"], blocked_providers: ["bedrock"] },
    })
    const user = userEvent.setup()
    renderGuardrail()
    expect(await screen.findByText("Allowed Model Makers")).toBeInTheDocument()
    await user.click(
      await screen.findByRole("button", { name: "Remove Amazon Bedrock" }),
    )
    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          expected_version: "version-a",
          allowed_providers: null,
          allowed_vendors: ["meta"],
          blocked_providers: [],
          blocked_vendors: [],
        },
      ]),
    )
  })

  it("removes a chip by saving the active list and clearing the opposite side", async () => {
    const api = mockApi({
      lists: { blocked_providers: ["bedrock", "openai"] },
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Remove Amazon Bedrock" }),
    )

    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: ["openai"],
          blocked_vendors: [],
        },
      ]),
    )
  })

  it("clears the old side when switching mode with items", async () => {
    const api = mockApi({ lists: { blocked_providers: ["bedrock"] } })
    const user = userEvent.setup()
    renderGuardrail()

    await screen.findByRole("list", { name: "Blocked Providers" })
    await switchMode(user, "Only allow…")
    await confirmSwitch(user)

    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: null,
          blocked_vendors: null,
        },
      ]),
    )
    expect(
      await screen.findByRole("button", { name: "Add allowed providers" }),
    ).toBeEnabled()
  })

  it.each([
    { scope: { kind: "organization", name: "Acme" } as const, ending: "" },
    { scope: PLATFORM, ending: " Your organization's rules still apply." },
  ])(
    "asks before a $scope.kind switch clears its lists, and cancelling keeps them",
    async ({ scope, ending }) => {
      const api = mockApi({
        lists: {
          blocked_providers: ["bedrock", "deepinfra"],
          blocked_vendors: ["Meta"],
        },
      })
      const user = userEvent.setup()
      renderGuardrail({ scope })

      await screen.findByRole("list", { name: "Blocked Providers" })
      await switchMode(user, "Only allow…")
      const dialog = await screen.findByRole("alertdialog")
      expect(dialog).toHaveTextContent(
        `Switching clears the 2 blocked providers and 1 blocked model maker you saved. Those blocks stop applying right away, and nothing is restricted here until you add to the new lists.${ending}Cancel`,
      )
      await user.click(within(dialog).getByRole("button", { name: "Cancel" }))

      await waitFor(() =>
        expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument(),
      )
      expect(api.writes).toEqual([])
      expect(
        screen.getByRole("button", { name: /Restriction mode/ }),
      ).toHaveTextContent("Allow all except…")
      expect(
        screen.getByRole("list", { name: "Blocked Providers" }),
      ).toBeInTheDocument()
    },
  )

  it.each([
    {
      lists: { allowed_providers: ["mistral"] },
      to: "Allow all except…" as const,
      says: "Switching clears the 1 allowed provider you saved. That limit stops applying right away",
    },
    {
      lists: { blocked_vendors: ["Meta"] },
      to: "Only allow…" as const,
      says: "Switching clears the 1 blocked model maker you saved. That block stops applying right away",
    },
  ])("says what switching to $to lifts", async ({ lists, to, says }) => {
    mockApi({ lists })
    const user = userEvent.setup()
    renderGuardrail()

    await screen.findByRole("list")
    await switchMode(user, to)

    expect(await screen.findByRole("alertdialog")).toHaveTextContent(says)
  })

  it("goes back to the old mode and lists when the switch is refused", async () => {
    mockApi({
      lists: { allowed_providers: ["mistral"] },
      writeRefusal: { status: 503, detail: "Unavailable" },
    })
    const user = userEvent.setup()
    renderGuardrail()

    await screen.findByRole("list", { name: "Allowed Providers" })
    await switchMode(user, "Allow all except…")
    await confirmSwitch(user)

    expect(await screen.findByText(/Unavailable/)).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Restriction mode/ }),
    ).toHaveTextContent("Only allow…")
    expect(
      screen.getByRole("list", { name: "Allowed Providers" }),
    ).toBeInTheDocument()
  })

  it("switches mode without saving when the old side is empty", async () => {
    const api = mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await screen.findByRole("button", { name: "Add blocked providers" })
    await switchMode(user, "Only allow…")

    expect(
      await screen.findByRole("button", { name: "Add allowed providers" }),
    ).toBeEnabled()
    expect(api.writes).toEqual([])
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()
  })

  it("asks before a removal that would keep no model, and saves only once confirmed", async () => {
    const api = mockApi({
      lists: { allowed_providers: ["bedrock", "openai"] },
      providers: [{ ...PROVIDERS[0], model_count: 0 }, ...PROVIDERS.slice(1)],
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Remove OpenAI" }),
    )
    const confirm = await screen.findByRole("alertdialog", {
      name: "Refuse every model?",
    })
    expect(api.writes).toEqual([])

    await user.click(
      within(confirm).getByRole("button", {
        name: "Save and refuse every model",
      }),
    )
    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: ["bedrock"],
          allowed_vendors: null,
          blocked_providers: null,
          blocked_vendors: null,
        },
      ]),
    )
  })

  it("removes an allowed chip without asking when models remain", async () => {
    const api = mockApi({
      lists: { allowed_providers: ["bedrock", "openai"] },
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Remove OpenAI" }),
    )
    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: ["bedrock"],
          allowed_vendors: null,
          blocked_providers: null,
          blocked_vendors: null,
        },
      ]),
    )
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()
  })

  it("folds a list past eight names behind +N more", async () => {
    const names = Array.from({ length: 11 }, (_, index) => `provider${index}`)
    mockApi({ lists: { blocked_providers: names } })
    const user = userEvent.setup()
    renderGuardrail()

    const list = await screen.findByRole("list", { name: "Blocked Providers" })
    expect(
      within(list).getAllByRole("button", { name: /^Remove/ }),
    ).toHaveLength(8)
    await user.click(within(list).getByRole("button", { name: "+3 more" }))
    expect(
      within(list).getAllByRole("button", { name: /^Remove/ }),
    ).toHaveLength(11)
  })

  it("cuts a long name and keeps it whole in its title and remove", async () => {
    const long = "hugging-face-inference-endpoints-aws-us-east-1"
    mockApi({ lists: { blocked_providers: [long] } })
    renderGuardrail()

    const remove = await screen.findByRole("button", {
      name: `Remove ${long}`,
    })
    expect(screen.getByTitle(long).textContent?.endsWith("…")).toBe(true)
    expect(remove).toBeInTheDocument()
  })

  it("holds every control for a reader who cannot manage the organization", async () => {
    mockApi({ lists: { blocked_providers: ["bedrock"] } })
    renderGuardrail({ canManage: false })

    expect(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    ).toBeDisabled()
    expect(
      screen.getByRole("button", { name: /Restriction mode/ }),
    ).toBeDisabled()
    expect(
      screen.queryByRole("button", { name: "Remove Amazon Bedrock" }),
    ).not.toBeInTheDocument()
  })

  it("says the filters could not be read, holds Add, and retries", async () => {
    const api = mockApi({ policyRefusal: true })
    const user = userEvent.setup()
    renderGuardrail()

    expect(
      await screen.findByText(
        /Couldn't load this organization's provider access\. Requests still follow the saved filters\./,
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Add blocked providers" }),
    ).toBeDisabled()
    expect(screen.queryByText("None")).not.toBeInTheDocument()

    api.healPolicy()
    await user.click(screen.getByRole("button", { name: "Retry" }))
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Add blocked providers" }),
      ).toBeEnabled(),
    )
  })
})

describe("ProviderAccessControl: the dialog", () => {
  it("lists providers by who pays, counts the draft, and saves it with the opposite side cleared", async () => {
    const api = mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).getByText("Hosted")).toBeInTheDocument()
    expect(within(dialog).getByText("Your keys")).toBeInTheDocument()
    expect(within(dialog).getByText("140 models")).toBeInTheDocument()

    await user.click(
      within(dialog).getByRole("checkbox", { name: "Mistral AI" }),
    )
    expect(
      await within(dialog).findByText(
        "Acme keeps 170 of 205 models. Requests for the other 35 will be refused.",
      ),
    ).toBeInTheDocument()

    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: ["mistral"],
          blocked_vendors: [],
        },
      ]),
    )
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    )
  })

  it("lets a previously blocked provider be allowed once the mode switches, clearing the block", async () => {
    const api = mockApi({ lists: { blocked_providers: ["bedrock"] } })
    const user = userEvent.setup()
    renderGuardrail()

    await screen.findByRole("list", { name: "Blocked Providers" })
    await switchMode(user, "Only allow…")
    await confirmSwitch(user)
    await waitFor(() => expect(api.writes).toHaveLength(1))

    await user.click(
      await screen.findByRole("button", { name: "Add allowed providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    const bedrock = await within(dialog).findByRole("checkbox", {
      name: "Amazon Bedrock",
    })
    expect(bedrock).toBeEnabled()
    await user.click(bedrock)
    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() =>
      expect(api.writes.at(-1)).toEqual({
        allowed_providers: ["bedrock"],
        allowed_vendors: null,
        blocked_providers: null,
        blocked_vendors: null,
      }),
    )
  })

  it("asks before saving filters that keep no model", async () => {
    const api = mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    for (const name of [
      "Amazon Bedrock",
      "DeepInfra",
      "Mistral AI",
      "OpenAI",
    ]) {
      await user.click(await within(dialog).findByRole("checkbox", { name }))
    }
    expect(
      await within(dialog).findByText(
        "Acme keeps 0 of 205 models. Every request will be refused.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Requests for the other/)).not.toBeInTheDocument()

    const save = await within(dialog).findByRole("button", {
      name: "Save and refuse every model",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    const confirm = await screen.findByRole("alertdialog")
    expect(api.writes).toEqual([])
    await user.click(
      within(confirm).getByRole("button", {
        name: "Save and refuse every model",
      }),
    )
    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: ["bedrock", "deepinfra", "mistral", "openai"],
          blocked_vendors: [],
        },
      ]),
    )
  })

  it("keeps the selection and says why when the save is refused", async () => {
    mockApi({
      writeRefusal: {
        status: 400,
        detail: "mistral is on both the allowed and the blocked list",
      },
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "Mistral AI" }),
    )
    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    expect(
      await within(dialog).findByText(
        "mistral is on both the allowed and the blocked list",
      ),
    ).toBeInTheDocument()
    expect(
      within(dialog).getByRole("checkbox", { name: "Mistral AI" }),
    ).toBeChecked()
  })

  it("lists each own key on its own and warns which keys an allow list turns off", async () => {
    mockApi({
      lists: { allowed_providers: ["mistral"] },
      providers: [
        ...PROVIDERS.filter((option) => option.name !== "openai"),
        {
          name: "openai-team",
          display_name: "OpenAI · Team",
          sources: ["own_key"],
          model_count: 3,
        },
        {
          name: "openai-research",
          display_name: "OpenAI · Research",
          sources: ["own_key"],
          model_count: 2,
        },
      ],
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add allowed providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("checkbox", { name: "Amazon Bedrock" }),
    )
    expect(
      await within(dialog).findByText(
        /This turns off your keys OpenAI · Team and OpenAI · Research\./,
      ),
    ).toBeInTheDocument()

    await user.click(
      within(dialog).getByRole("checkbox", { name: "OpenAI · Team" }),
    )
    expect(
      await within(dialog).findByText(
        /This turns off your key OpenAI · Research\./,
      ),
    ).toBeInTheDocument()

    await user.type(
      within(dialog).getByRole("searchbox", { name: "Search providers" }),
      "research",
    )
    expect(within(dialog).getAllByRole("checkbox")).toHaveLength(1)
    expect(
      within(dialog).getByRole("checkbox", { name: "OpenAI · Research" }),
    ).toBeInTheDocument()
  })

  it("filters on Enter and saves nothing until a button is pressed", async () => {
    mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await within(dialog).findByRole("checkbox", { name: "Mistral AI" })
    await user.click(
      within(dialog).getByRole("checkbox", { name: "Mistral AI" }),
    )
    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())

    const search = within(dialog).getByRole("searchbox", {
      name: "Search providers",
    })
    await user.type(search, "deep{Enter}")

    expect(search).toHaveValue("deep")
    expect(save).toBeEnabled()
    expect(screen.getByRole("dialog")).toBeInTheDocument()
  })

  it("finds a provider however its name is spaced", async () => {
    mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await within(dialog).findByRole("checkbox", { name: "Mistral AI" })
    await user.type(
      within(dialog).getByRole("searchbox", { name: "Search providers" }),
      "Deep Infra",
    )

    expect(within(dialog).getAllByRole("checkbox")).toHaveLength(1)
    expect(
      within(dialog).getByRole("checkbox", { name: "DeepInfra" }),
    ).toBeInTheDocument()
    expect(within(dialog).queryByText(/This turns off/)).toBeNull()
  })

  it("says nothing matches a search, and how to get the provider", async () => {
    mockApi()
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await within(dialog).findByRole("checkbox", { name: "Mistral AI" })
    await user.type(
      within(dialog).getByRole("searchbox", { name: "Search providers" }),
      "xai",
    )
    expect(
      await within(dialog).findByText('No provider matches "xai".'),
    ).toBeInTheDocument()
    expect(
      within(dialog).getByText(/To use xAI, add a key/),
    ).toBeInTheDocument()
  })

  it("offers nothing to save where there is nothing to choose", async () => {
    mockApi({ providers: [] })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(
      await within(dialog).findByText(
        "No providers to choose yet. Add a key under Providers.",
      ),
    ).toBeInTheDocument()
    expect(
      within(dialog).queryByRole("button", { name: /^Save/ }),
    ).not.toBeInTheDocument()
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toBeEnabled()
  })

  it("shows a count and Clear instead of a wall of chips past eight", async () => {
    const many: ProviderFilterOption[] = Array.from(
      { length: 10 },
      (_, index) => ({
        name: `p${index}`,
        display_name: `Provider ${index}`,
        sources: ["hosted"],
        model_count: 1,
      }),
    )
    mockApi({
      providers: many,
      lists: { allowed_providers: many.map((option) => option.name) },
    })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add allowed providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(await within(dialog).findByText("10 selected")).toBeInTheDocument()
    await user.click(within(dialog).getByRole("button", { name: "Clear" }))
    expect(within(dialog).queryByText("10 selected")).not.toBeInTheDocument()
  })

  it("names model makers from the catalog and saves the maker list", async () => {
    const api = mockApi({ lists: { blocked_vendors: ["meta"] } })
    const user = userEvent.setup()
    renderGuardrail()

    const blocked = await screen.findByRole("list", {
      name: "Blocked Model Makers",
    })
    expect(await within(blocked).findByText("Meta")).toBeInTheDocument()

    await user.click(
      screen.getByRole("button", { name: "Add blocked model makers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "Z.ai" }),
    )
    const save = await within(dialog).findByRole("button", {
      name: "Save 2 model makers",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() =>
      expect(api.writes).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: [],
          blocked_vendors: ["meta", "z.ai"],
        },
      ]),
    )
  })

  it("holds Save while the draft cannot be counted", async () => {
    const api = mockApi({ previewRefusalFor: "deepinfra" })
    const user = userEvent.setup()
    renderGuardrail()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "DeepInfra" }),
    )

    expect(
      await within(dialog).findByText(
        /Couldn't count the models these filters keep/,
      ),
    ).toBeInTheDocument()
    expect(
      within(dialog).getByRole("button", { name: "Save 1 provider" }),
    ).toBeDisabled()
    expect(within(dialog).getByRole("button", { name: "Retry" })).toBeEnabled()
    expect(api.writes).toEqual([])
  })
})

function workspaceWrites(): { url: string; method: string }[] {
  return vi.mocked(globalThis.fetch).mock.calls.map(([input, init]) => ({
    url: String(input),
    method: init?.method ?? "GET",
  }))
}

describe("ProviderAccessControl: a workspace", () => {
  it("shows what the organization blocks under each row, with no way to remove it", async () => {
    mockApi({
      lists: { blocked_providers: ["deepinfra"] },
      organization: {
        blocked_providers: ["bedrock"],
        blocked_vendors: ["meta"],
      },
    })
    renderGuardrail({ scope: PLATFORM })

    const providers = await screen.findByRole("list", {
      name: "Blocked by your organization: Blocked Providers",
    })
    expect(
      await within(providers).findByText("Amazon Bedrock"),
    ).toBeInTheDocument()
    expect(within(providers).queryByRole("button")).toBeNull()
    expect(
      within(
        screen.getByRole("list", {
          name: "Blocked by your organization: Blocked Model Makers",
        }),
      ).getByText("Meta"),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Remove DeepInfra" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Everything else your organization allows/),
    ).toBeInTheDocument()
    expect(screen.getByText(/this workspace can use\./)).toBeInTheDocument()
  })

  it("names what an organization that only allows some permits", async () => {
    mockApi({ organization: { allowed_providers: ["mistral"] } })
    renderGuardrail({ scope: PLATFORM })

    const allowed = await screen.findByRole("list", {
      name: "Your organization only allows: Blocked Providers",
    })
    expect(await within(allowed).findByText("Mistral AI")).toBeInTheDocument()
    expect(screen.queryByText("Blocked by your organization")).toBeNull()
  })

  it("adds no organization line where the organization lists nothing", async () => {
    mockApi()
    renderGuardrail({ scope: PLATFORM })

    // Enabled once the policy read, which carries the organization's lists, answers.
    const add = await screen.findByRole("button", {
      name: "Add blocked providers",
    })
    await waitFor(() => expect(add).toBeEnabled())
    expect(screen.queryByText(/your organization only allows/i)).toBeNull()
    expect(screen.queryByText("Blocked by your organization")).toBeNull()
  })

  it("disables what the organization blocks in the dialog, and saves to the workspace", async () => {
    const user = userEvent.setup()
    const api = mockApi({
      version: "v1",
      organization: { blocked_providers: ["bedrock"] },
    })
    renderGuardrail({ scope: PLATFORM })
    // The read's version remounts the editor, so the button is asked for again.
    const add = () =>
      screen.getByRole("button", { name: "Add blocked providers" })
    await screen.findByText("Amazon Bedrock")
    await waitFor(() => expect(add()).toBeEnabled())
    await user.click(add())
    const dialog = await screen.findByRole("dialog")

    expect(
      within(dialog).getByText(
        "Platform never uses these providers, even through your own keys.",
      ),
    ).toBeInTheDocument()
    const blocked = await within(dialog).findByRole("checkbox", {
      name: "Amazon Bedrock, blocked by your organization",
    })
    expect(blocked).toBeDisabled()
    expect(
      within(dialog).getByText("Blocked by your organization"),
    ).toBeInTheDocument()
    await user.click(
      within(dialog).getByRole("checkbox", { name: "DeepInfra" }),
    )
    const save = within(dialog).getByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() => expect(api.writes).toHaveLength(1))
    expect(api.writes[0]).toMatchObject({
      blocked_providers: ["deepinfra"],
      expected_version: "v1",
    })
    expect(api.previews.at(-1)).toMatchObject({ workspace_id: "ws-1" })
    expect(workspaceWrites().filter((call) => call.method === "PUT")).toEqual([
      {
        url: expect.stringContaining("/workspaces/ws-1/provider-filters"),
        method: "PUT",
      },
    ])
  })

  it("counts an open draft again when the organization's lists change", async () => {
    const user = userEvent.setup()
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const api = mockApi({ version: "v1" })
    renderGuardrail({ scope: PLATFORM, client })
    const add = () =>
      screen.getByRole("button", { name: "Add blocked providers" })
    await waitFor(() => expect(add()).toBeEnabled())
    await user.click(add())
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "DeepInfra" }),
    )
    await waitFor(() =>
      expect(
        within(dialog).getByRole("button", { name: "Save 1 provider" }),
      ).toBeEnabled(),
    )
    const counted = api.previews.length

    api.organization.blocked_providers = ["bedrock"]
    await client.invalidateQueries({
      predicate: ({ queryKey }) => queryKey[2] === "provider-filters",
    })

    await within(dialog).findByRole("checkbox", {
      name: "Amazon Bedrock, blocked by your organization",
    })
    await waitFor(() =>
      expect(api.previews.slice(counted)).toContainEqual(
        api.previews[counted - 1],
      ),
    )
  })

  it("asks before a removal that would leave the workspace no model", async () => {
    const user = userEvent.setup()
    const api = mockApi({
      lists: { allowed_providers: ["mistral", "gone"] },
    })
    renderGuardrail({ scope: PLATFORM })

    await user.click(
      await screen.findByRole("button", { name: "Remove Mistral AI" }),
    )

    const dialog = await screen.findByRole("alertdialog")
    expect(dialog).toHaveTextContent("Platform keeps none of its")
    expect(api.writes).toHaveLength(0)
    await user.click(
      within(dialog).getByRole("button", {
        name: "Save and refuse every model",
      }),
    )
    await waitFor(() => expect(api.writes).toHaveLength(1))
  })

  it("shows the newer lists and says why when another change got there first", async () => {
    const user = userEvent.setup()
    mockApi({
      version: "v1",
      lists: { blocked_providers: ["deepinfra"] },
      conflict: { blocked_providers: ["deepinfra", "mistral"] },
    })
    renderGuardrail({ scope: PLATFORM })

    await user.click(
      await screen.findByRole("button", { name: "Remove DeepInfra" }),
    )

    expect(
      await screen.findByRole("button", { name: "Remove Mistral AI" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/The filters changed\. Reload before saving\./),
    ).toBeInTheDocument()
  })

  it("is read-only for a member, who asks for no preview", async () => {
    const api = mockApi({
      lists: { blocked_providers: ["deepinfra"], blocked_vendors: ["meta"] },
    })
    renderGuardrail({ scope: PLATFORM, canManage: false })

    expect(await screen.findByText("Meta")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /^Remove/ })).toBeNull()
    expect(
      screen.getByRole("button", { name: "Add blocked providers" }),
    ).toBeDisabled()
    expect(api.previews).toHaveLength(0)
  })
})
