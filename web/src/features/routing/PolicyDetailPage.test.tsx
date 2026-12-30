import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { PolicySpec } from "@/client"
import { PolicyDetailPage } from "@/features/routing/PolicyDetailPage"
import { PolicyTestGroup } from "@/features/routing/PolicyTestGroup"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { apiKey, bootstrap, SURFACES } from "@/tests/fixtures"
import {
  adminContext,
  CHAIN,
  EXPLAINED,
  mockApi,
  policy,
  policyWrites,
  renderInWorkspace,
  renderPage,
  UNKNOWN_ROUTER,
  WEIGHTED,
} from "@/tests/routing"

afterEach(() => {
  vi.restoreAllMocks()
})

type TestUser = ReturnType<typeof userEvent.setup>

const PRIORITY: PolicySpec = {
  select: [
    { router: "priority", candidates: ["openai:gpt-5-nano", "openai:gpt-5"] },
    { default: "openai:gpt-5" },
  ],
}

/** Every section a policy can combine, at once. */
const COMBINED: PolicySpec = {
  select: [
    { when: { budget_used_pct: { gte: 80 } }, target: "openai:gpt-5-nano" },
    {
      router: "weighted",
      candidates: ["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
      weights: { "openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30 },
    },
    { default: "openai:gpt-5" },
  ],
  on_failure: ["anthropic:claude-haiku-4-5"],
  guardrails: [{ profile: "pii", mode: "monitor", on_unavailable: "monitor" }],
}

function renderPolicy(name: string, url = `/routing/${name}`) {
  return renderPage(<PolicyDetailPage name={name} />, url, [
    { path: "/routing/$name", element: <p>Moved</p> },
  ])
}

/** The section named `title`, for queries inside it. */
async function section(title: string) {
  return within(await screen.findByRole("region", { name: title }))
}

async function save(user: TestUser, label: string) {
  await user.click(screen.getByRole("button", { name: label }))
}

function lastWrite(calls: { url: string; method: string; body: unknown }[]) {
  const writes = policyWrites(calls)
  expect(writes.length).toBeGreaterThan(0)
  return writes[writes.length - 1]
}

describe("PolicyDetailPage", () => {
  it("opens a policy naming an unknown router read-only", async () => {
    const { calls } = mockApi([
      policy("smart", UNKNOWN_ROUTER, { is_dynamic: true }),
    ])
    renderPolicy("smart")

    expect(
      await screen.findByText(/Uses options this page cannot show yet/),
    ).toBeInTheDocument()
    const spec = await section("Stored spec")
    expect(spec.getByText(/"cheapest"/)).toBeInTheDocument()
    expect(screen.queryByRole("radio")).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /^Save / }),
    ).not.toBeInTheDocument()
    expect(policyWrites(calls)).toHaveLength(0)
  })

  it("points a read-only policy's guardrails at the organization's Guardrails page", async () => {
    mockApi([
      policy(
        "smart",
        {
          ...UNKNOWN_ROUTER,
          guardrails: [{ profile: "pii", mode: "block" }],
        },
        { is_dynamic: true },
      ),
    ])
    renderPolicy("smart")

    const guardrails = await section("Guardrails")
    expect(
      await guardrails.findByRole("link", { name: "Guardrails page" }),
    ).toHaveAttribute("href", "/organization/guardrails")
  })

  it("names the Guardrails page without a link where the deployment does not serve it", async () => {
    mockApi([
      policy(
        "smart",
        {
          ...UNKNOWN_ROUTER,
          guardrails: [{ profile: "pii", mode: "block" }],
        },
        { is_dynamic: true },
      ),
    ])
    renderPage(
      <DeploymentProvider
        value={bootstrap({
          surfaces: SURFACES.filter((one) => one !== "organization_guardrails"),
        })}
      >
        <PolicyDetailPage name="smart" />
      </DeploymentProvider>,
      "/routing/smart",
      [{ path: "/routing/$name", element: <p>Moved</p> }],
    )

    const guardrails = await section("Guardrails")
    expect(
      await guardrails.findByText(
        /Profiles and the service are managed on the/,
      ),
    ).toHaveTextContent("managed on the Guardrails page.")
    expect(
      guardrails.queryByRole("link", { name: "Guardrails page" }),
    ).toBeNull()
  })

  it("shows every section of a policy and where its requests go", async () => {
    mockApi([policy("fast", CHAIN)])
    renderPolicy("fast")

    expect(
      await screen.findByRole("heading", { level: 1, name: "fast" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("radio", { name: "Smart router" }),
    ).not.toBeInTheDocument()
    for (const title of [
      "Name",
      "Main selection",
      "Fallback chain",
      "Budget tier-down",
      "Guardrails",
    ]) {
      expect(screen.getByRole("heading", { name: title })).toBeInTheDocument()
    }
    expect(
      screen.getByRole("region", { name: "Where requests go" }),
    ).toHaveTextContent(/Requests to fast go to .*If that fails/)
    expect(screen.getByRole("link", { name: "Routing" })).toHaveAttribute(
      "href",
      "/routing",
    )
    // Nothing to save until something changes.
    expect(
      screen.getByRole("button", { name: "Save fallback chain" }),
    ).toBeDisabled()
    // The same rule the create form states, in the same words.
    expect(
      within(screen.getByRole("region", { name: "Fallback chain" })).getByText(
        /missing or rejected provider key, or a request it refuses as invalid\. Not once the answer has started streaming/,
      ),
    ).toBeInTheDocument()
  })

  it("opens a policy combining every section and saves one without touching the rest", async () => {
    const { calls } = mockApi([policy("mixed", COMBINED)])
    const user = userEvent.setup()
    renderPolicy("mixed")

    const shares = await screen.findAllByRole("textbox", { name: /share/i })
    expect(shares.map((share) => (share as HTMLInputElement).value)).toEqual([
      "70",
      "30",
    ])
    expect(
      screen.getByRole("textbox", { name: /budget used at least/i }),
    ).toHaveValue("80")
    expect(screen.getByRole("textbox", { name: /profile/i })).toHaveValue("pii")

    // Unlike a new fallback, an existing policy may keep no backup at all.
    await user.click(screen.getByRole("button", { name: "Remove backup 1" }))
    await save(user, "Save fallback chain")

    const { on_failure, ...rest } = COMBINED
    expect(on_failure).toHaveLength(1)
    expect(lastWrite(calls).spec).toEqual(rest)
    expect(lastWrite(calls).name).toBe("mixed")
  })

  it("renames a policy, sending rename_from, and follows it to its new address", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    const name = await screen.findByRole("textbox", { name: /^name$/i })
    await user.clear(name)
    await user.type(name, "speedy")
    // The consequence sits next to the field, before anything is saved.
    expect(
      screen.getByText(/Callers have to send the new name/),
    ).toBeInTheDocument()
    await save(user, "Rename")

    const body = lastWrite(calls) as { name: string; rename_from?: string }
    expect(body.name).toBe("speedy")
    expect(body.rename_from).toBe("fast")
    // The rest of the policy rides on the same write.
    expect(lastWrite(calls).spec).toEqual(CHAIN)
    expect(await screen.findByText("Moved")).toBeInTheDocument()
  })

  it("omits rename_from when a section is saved under the same name", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    await user.click(
      await screen.findByRole("button", { name: "Remove backup 1" }),
    )
    await save(user, "Save fallback chain")

    const body = lastWrite(calls) as { rename_from?: string; spec: PolicySpec }
    expect(body.rename_from).toBeUndefined()
    expect(body.spec).toEqual({ select: [{ default: "openai:gpt-5-mini" }] })
  })

  it("refuses a new name that carries a delimiter", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    const name = await screen.findByRole("textbox", { name: /^name$/i })
    await user.clear(name)
    await user.type(name, "openai:gpt-5")

    expect(screen.getByText(/cannot contain/)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Rename" })).toBeDisabled()
    expect(policyWrites(calls)).toHaveLength(0)
  })

  it("adds a split to a plain fallback, starting from its main model", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    await user.click(
      await screen.findByRole("radio", { name: "Split traffic" }),
    )
    expect(screen.getByRole("combobox", { name: /model 1/i })).toHaveValue(
      "openai:gpt-5-mini",
    )
    await user.type(
      screen.getByRole("combobox", { name: /model 2/i }),
      "anthropic:claude-sonnet-4-5",
    )
    await user.keyboard("{Escape}")
    await save(user, "Save main selection")

    expect(lastWrite(calls).spec).toEqual({
      select: [
        {
          router: "weighted",
          candidates: ["openai:gpt-5-mini", "anthropic:claude-sonnet-4-5"],
          weights: {
            "openai:gpt-5-mini": 50,
            "anthropic:claude-sonnet-4-5": 50,
          },
        },
        { default: "openai:gpt-5-mini" },
      ],
      // The chain is another section's, written back as stored.
      on_failure: ["anthropic:claude-haiku-4-5"],
    })
  })

  it("goes back to one model, the one the pool had marked", async () => {
    const { calls } = mockApi([policy("spill", PRIORITY, { is_dynamic: true })])
    const user = userEvent.setup()
    renderPolicy("spill")

    await user.click(await screen.findByRole("radio", { name: "One model" }))
    await save(user, "Save main selection")

    expect(lastWrite(calls).spec).toEqual({
      select: [{ default: "openai:gpt-5" }],
    })
  })

  it("puts the fallthrough in the pool rather than asking for it twice", async () => {
    // A stored spec that omitted its default from `candidates` still shows
    // it, because the gateway appends it.
    mockApi([
      policy("spill", {
        select: [
          { router: "priority", candidates: ["openai:gpt-5-nano"] },
          { default: "openai:gpt-5" },
        ],
      }),
    ])
    renderPolicy("spill")

    expect(
      await screen.findByRole("combobox", { name: /model 1/i }),
    ).toHaveValue("openai:gpt-5-nano")
    expect(screen.getByRole("combobox", { name: /model 2/i })).toHaveValue(
      "openai:gpt-5",
    )
    expect(
      screen.getAllByRole("radio", { name: /serves on opt-out/i })[1],
    ).toBeChecked()
    expect(
      screen.queryByRole("combobox", { name: /^main model$/i }),
    ).not.toBeInTheDocument()
  })

  it("marking a different model changes the saved default, not the pool", async () => {
    const { calls } = mockApi([policy("spill", PRIORITY, { is_dynamic: true })])
    const user = userEvent.setup()
    renderPolicy("spill")

    await user.click(
      (await screen.findAllByRole("radio", { name: /serves on opt-out/i }))[0],
    )
    await save(user, "Save main selection")

    expect(lastWrite(calls).spec.select).toEqual([
      { router: "priority", candidates: ["openai:gpt-5-nano", "openai:gpt-5"] },
      { default: "openai:gpt-5-nano" },
    ])
  })

  it("keeps a priority policy's pool when another section is saved", async () => {
    const { calls } = mockApi([policy("spill", PRIORITY, { is_dynamic: true })])
    const user = userEvent.setup()
    renderPolicy("spill")

    const chain = await section("Fallback chain")
    await user.click(chain.getByRole("button", { name: "Add a backup" }))
    await user.type(
      screen.getByRole("combobox", { name: /^backup 1$/i }),
      "anthropic:claude-haiku-4-5",
    )
    await user.keyboard("{Escape}")
    await save(user, "Save fallback chain")

    expect(lastWrite(calls).spec).toEqual({
      ...PRIORITY,
      on_failure: ["anthropic:claude-haiku-4-5"],
    })
  })

  it("orders a spill-over policy's models", async () => {
    mockApi([
      policy(
        "spill",
        {
          select: [
            {
              router: "priority",
              candidates: ["openai:gpt-5-mini", "openai:gpt-5"],
            },
            { default: "openai:gpt-5" },
          ],
        },
        { is_dynamic: true },
      ),
    ])
    renderPolicy("spill")

    expect(
      await screen.findByText("Send each request to the first with room"),
    ).toBeInTheDocument()
    expect(screen.getByRole("radio", { name: "Spill over" })).toBeChecked()
    expect(
      screen.getByRole("button", { name: "Move model 1 up" }),
    ).toBeDisabled()
  })

  it("drains a model from a split without removing it", async () => {
    const { calls } = mockApi([
      policy("balanced", WEIGHTED, { is_dynamic: true }),
    ])
    const user = userEvent.setup()
    renderPolicy("balanced")

    const shares = await screen.findAllByRole("textbox", { name: /share/i })
    await user.clear(shares[1])
    await user.type(shares[1], "0")
    expect(
      screen.getByText(/No weighted traffic; still tried if another fails/),
    ).toBeInTheDocument()
    await save(user, "Save main selection")

    expect(lastWrite(calls).spec.select[0]).toEqual({
      router: "weighted",
      candidates: ["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
      weights: { "openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 0 },
    })
  })

  it("keeps a fractional share typeable and refuses a non-numeric one", async () => {
    const { calls } = mockApi([
      policy("balanced", WEIGHTED, { is_dynamic: true }),
    ])
    const user = userEvent.setup()
    renderPolicy("balanced")

    const shares = await screen.findAllByRole("textbox", { name: /share/i })
    const saveButton = screen.getByRole("button", {
      name: "Save main selection",
    })
    await user.clear(shares[0])
    await user.type(shares[0], "Infinity")
    expect(
      screen.getByText(/Every share is a number of zero or more/),
    ).toBeInTheDocument()
    expect(saveButton).toBeDisabled()

    await user.clear(shares[0])
    await user.type(shares[0], "-5")
    expect(saveButton).toBeDisabled()

    await user.clear(shares[0])
    await user.type(shares[0], "7.5")
    expect(shares[0]).toHaveValue("7.5")
    await user.click(saveButton)

    expect(lastWrite(calls).spec.select[0].weights).toEqual({
      "openai:gpt-5": 7.5,
      "anthropic:claude-sonnet-4-5": 30,
    })
  })

  it("saves a loosely spelled backend back under its normal name", async () => {
    // The gateway resolves a backend on `name.strip().lower()`.
    const loose: PolicySpec = {
      select: [
        { ...WEIGHTED.select[0], router: " Weighted " },
        WEIGHTED.select[1],
      ],
    }
    const { calls } = mockApi([policy("balanced", loose, { is_dynamic: true })])
    const user = userEvent.setup()
    renderPolicy("balanced")

    expect(
      await screen.findByRole("radio", { name: "Split traffic" }),
    ).toBeChecked()
    const chain = await section("Fallback chain")
    await user.click(chain.getByRole("button", { name: "Add a backup" }))
    await user.type(
      screen.getByRole("combobox", { name: /^backup 1$/i }),
      "openai:gpt-5-mini",
    )
    await user.keyboard("{Escape}")
    await save(user, "Save fallback chain")

    expect(lastWrite(calls).spec.select[0]).toEqual(WEIGHTED.select[0])
  })

  it("will not save a split where every share is zero, or one naming a model twice", async () => {
    const { calls } = mockApi([
      policy("balanced", WEIGHTED, { is_dynamic: true }),
    ])
    const user = userEvent.setup()
    renderPolicy("balanced")

    for (const share of await screen.findAllByRole("textbox", {
      name: /share/i,
    })) {
      await user.clear(share)
      await user.type(share, "0")
    }
    expect(
      screen.getByText(/at least one model a share above zero/i),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Save main selection" }),
    ).toBeDisabled()

    const second = screen.getByRole("combobox", { name: /model 2/i })
    await user.clear(second)
    await user.type(second, "openai:gpt-5")
    await user.keyboard("{Escape}")
    expect(screen.getByText(/name each model once/i)).toBeInTheDocument()
    expect(policyWrites(calls)).toHaveLength(0)
  })

  it("adds a model to a split with no traffic until a share is set", async () => {
    mockApi([policy("balanced", WEIGHTED, { is_dynamic: true })])
    const user = userEvent.setup()
    renderPolicy("balanced")

    await user.click(await screen.findByRole("button", { name: "Add a model" }))
    expect(screen.getAllByRole("textbox", { name: /share/i })[2]).toHaveValue(
      "0",
    )
  })

  it("counts the pool and the backups against one cap", async () => {
    mockApi([
      policy("wide", {
        select: [
          {
            router: "priority",
            candidates: [
              "openai:gpt-5-nano",
              "openai:gpt-5-mini",
              "openai:gpt-5",
            ],
          },
          { default: "openai:gpt-5" },
        ],
        on_failure: ["anthropic:claude-haiku-4-5", "openai:gpt-4o"],
      }),
    ])
    renderPolicy("wide")

    const chain = await section("Fallback chain")
    expect(chain.getByRole("button", { name: "Add a backup" })).toBeDisabled()
    const main = await section("Main selection")
    expect(main.getByRole("button", { name: "Add a model" })).toBeDisabled()
    expect(
      main.getByText(/dispatches at most 5 models, counting the backups/),
    ).toBeInTheDocument()
  })

  it("adds a budget tier-down and refuses one that could never fire", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    await user.click(
      await screen.findByRole("button", { name: "Add a tier-down" }),
    )
    await user.type(
      screen.getByRole("combobox", { name: /^use instead$/i }),
      "openai:gpt-5-nano",
    )
    await user.keyboard("{Escape}")
    const threshold = screen.getByRole("textbox", {
      name: /budget used at least/i,
    })
    await user.clear(threshold)
    await user.type(threshold, "100")
    expect(screen.getByText("Must be under 100.")).toBeInTheDocument()
    const saveButton = screen.getByRole("button", {
      name: "Save budget tier-down",
    })
    expect(saveButton).toBeDisabled()

    await user.clear(threshold)
    await user.type(threshold, "90")
    await user.click(saveButton)
    expect(lastWrite(calls).spec).toEqual({
      select: [
        { when: { budget_used_pct: { gte: 90 } }, target: "openai:gpt-5-nano" },
        { default: "openai:gpt-5-mini" },
      ],
      on_failure: ["anthropic:claude-haiku-4-5"],
    })
  })

  it("adds a guardrail, warning when it makes the service a hard dependency", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)])
    const user = userEvent.setup()
    renderPolicy("fast")

    const guardrails = await section("Guardrails")
    expect(
      guardrails.getByRole("link", { name: "Guardrails page" }),
    ).toHaveAttribute("href", "/organization/guardrails")
    await waitFor(() =>
      expect(
        guardrails.getByRole("button", { name: "Add a guardrail" }),
      ).toBeEnabled(),
    )
    await user.click(
      guardrails.getByRole("button", { name: "Add a guardrail" }),
    )
    expect(
      screen.getByText(/rejects every request through this policy/),
    ).toBeInTheDocument()
    await user.type(
      screen.getByRole("textbox", { name: /profile/i }),
      "prompt-injection",
    )
    await save(user, "Save guardrails")

    expect(lastWrite(calls).spec.guardrails).toEqual([
      { profile: "prompt-injection", mode: "block", on_unavailable: "block" },
    ])
  })

  it("disables adding a guardrail when no guardrails service is configured", async () => {
    mockApi([policy("fast", CHAIN)], null)
    renderPolicy("fast")

    const guardrails = await section("Guardrails")
    await waitFor(() =>
      expect(
        guardrails.getByRole("button", { name: "Add a guardrail" }),
      ).toBeDisabled(),
    )
    expect(
      guardrails.getByText(/No guardrails service is configured/),
    ).toBeInTheDocument()
    expect(
      guardrails.getByRole("link", { name: "Guardrails page" }),
    ).toHaveAttribute("href", "/organization/guardrails")
  })

  it("opens the user's own row when the address names one", async () => {
    mockApi([
      policy("cheap", CHAIN),
      policy("cheap", PRIORITY, { user_id: "u-bob" }),
    ])
    renderPolicy("cheap", "/routing/cheap?user=u-bob")

    expect(
      await screen.findByRole("combobox", { name: /model 1/i }),
    ).toHaveValue("openai:gpt-5-nano")
  })

  it("says so when the policy is not there", async () => {
    mockApi([policy("fast", CHAIN)])
    renderPolicy("gone")

    expect(
      await screen.findByRole("heading", { name: "Policy not found" }),
    ).toBeInTheDocument()
  })
})

describe("PolicyDetailPage for an alias", () => {
  const ALIAS = {
    name: "legacy",
    target: "openai:gpt-4o-mini",
    source: "stored",
    user_id: null,
  }

  it("keeps the name fixed and offers only the one target", async () => {
    mockApi([], "http://guardrails:8000", [ALIAS])
    renderPolicy("legacy")

    expect(
      await screen.findByText(/An alias name is its key/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("textbox", { name: /^name$/i }),
    ).not.toBeInTheDocument()
    expect(screen.getByText(/An alias holds one target/)).toBeInTheDocument()
    expect(
      screen.queryByRole("heading", { name: "Fallback chain" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("radio", { name: "Split traffic" }),
    ).not.toBeInTheDocument()
  })

  it("writes an alias edit back to the alias's own workspace", async () => {
    const OTHER_WORKSPACE = "66666666-6666-6666-6666-666666666666"
    const { calls } = mockApi([], null, [], {
      context: adminContext(),
      memberPolicies: [],
      memberAliases: [
        {
          name: "elsewhere-alias",
          target: "openai:gpt-5",
          source: "stored",
          user_id: null,
          workspace_id: OTHER_WORKSPACE,
        },
      ],
    })
    const user = userEvent.setup()
    renderInWorkspace(
      <PolicyDetailPage name="elsewhere-alias" />,
      "/routing/elsewhere-alias",
    )

    const main = await screen.findByRole("combobox", { name: /^main model$/i })
    await user.clear(main)
    await user.type(main, "openai:gpt-5-mini")
    await user.keyboard("{Escape}")
    await save(user, "Save main selection")

    const written = calls.find(
      (call) =>
        call.method === "POST" &&
        call.url.includes(`${API_ROOT}/organizations/me/aliases`),
    )
    expect(written?.body).toMatchObject({
      name: "elsewhere-alias",
      target: "openai:gpt-5-mini",
      workspace_id: OTHER_WORKSPACE,
    })
  })
})

describe("PolicyDetailPage read-only", () => {
  it("shows a config.yml policy without a control that writes", async () => {
    mockApi()
    renderPolicy("auto")

    expect(
      await screen.findByText(/Set in config.yml, so it is read-only here/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /^Save/ })).toBeNull()
    // The one field is the test's simulated budget, which writes nothing.
    const test = await section("Test")
    expect(screen.getAllByRole("textbox")).toEqual([
      test.getByRole("textbox", { name: /Budget used/ }),
    ])
    expect(
      screen.getByText(/From 80% of budget: gpt-5-nano · OpenAI/),
    ).toBeInTheDocument()
  })

  it("says a policy switches on a condition it does not word, rather than none", async () => {
    mockApi([
      policy("api-authored", {
        select: [
          {
            when: { budget_used_pct: { gt: 80 } },
            target: "openai:gpt-5-nano",
          },
          { default: "openai:gpt-5-mini" },
        ],
      }),
    ])
    renderPolicy("api-authored")

    const tierDowns = await section("Budget tier-down")
    expect(
      tierDowns.getByText(
        "Set by a condition this page cannot show. See Stored spec below.",
      ),
    ).toBeInTheDocument()
    expect(tierDowns.queryByText("None")).toBeNull()
  })

  it("lists the tier-downs it can word and says there are others", async () => {
    mockApi([
      policy("mixed", {
        select: [
          {
            when: { budget_used_pct: { gte: 90 } },
            target: "openai:gpt-5-nano",
          },
          {
            when: { budget_used_pct: { gte: 50 }, user_id: "alice" },
            target: "openai:gpt-5",
          },
          { default: "openai:gpt-5-mini" },
        ],
      }),
    ])
    renderPolicy("mixed")

    const tierDowns = await section("Budget tier-down")
    expect(tierDowns.getByText(/From 90% of budget/)).toBeInTheDocument()
    expect(tierDowns.queryByText(/From 50% of budget/)).toBeNull()
    expect(
      tierDowns.getByText(
        "Also set by a condition this page cannot show. See Stored spec below.",
      ),
    ).toBeInTheDocument()
  })

  it("shows a policy it cannot edit without loss, with its spec in full", async () => {
    mockApi([
      policy("api-authored", {
        select: [
          { when: { key_id: "k-1" }, target: "openai:gpt-5-nano" },
          { default: "openai:gpt-5-mini" },
        ],
      }),
    ])
    renderPolicy("api-authored")

    expect(
      await screen.findByText(/Uses options this page cannot show yet/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /^Save/ })).toBeNull()
    expect(screen.getByText(/"key_id": "k-1"/)).toBeInTheDocument()
  })
})

describe("PolicyDetailPage test section", () => {
  it("shows what the stored spec compiles to, and what it left out", async () => {
    const { calls } = mockApi()
    renderPolicy("fast")

    const test = await section("Test")
    expect(await test.findByText(/gpt-5-mini · OpenAI/)).toBeInTheDocument()
    expect(test.getByText(/main model/)).toBeInTheDocument()
    expect(
      test.getByText(/is not in allowed_models for this caller/),
    ).toBeInTheDocument()
    const sent = calls.find((call) =>
      call.url.endsWith(`${API_ROOT}/routing/policies/explain`),
    )
    expect(sent?.body).toMatchObject({ name: "fast", spec: CHAIN })
    expect(policyWrites(calls)).toEqual([])
  })

  it("sends a config.yml policy by name and compiles again for a simulated budget", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi()
    renderPolicy("auto")

    const test = await section("Test")
    await test.findByText(/gpt-5-mini · OpenAI/)
    const explains = () =>
      calls.filter((call) => call.url.endsWith("/routing/policies/explain"))
    expect(explains()[0].body).not.toHaveProperty("spec")

    const budget = test.getByRole("textbox", { name: /Budget used/ })
    // Blank after trimming is no budget at all, so past the debounce nothing
    // compiles again, rather than once more at 0%.
    const before = explains().length
    await user.type(budget, "  ")
    await new Promise((resolve) => setTimeout(resolve, 400))
    expect(explains()).toHaveLength(before)

    // A budget that is not a number hides the plan rather than leaving the
    // last one under the field as if it answered it.
    await user.clear(budget)
    await user.type(budget, "abc")
    await waitFor(() =>
      expect(test.queryByRole("list", { name: "Tried in order" })).toBeNull(),
    )

    await user.clear(budget)
    await user.type(budget, "85")
    // Until the new value compiles, the last plan is marked as not current.
    expect(
      test.getByRole("list", { name: "Tried in order" }).parentElement,
    ).toHaveAttribute("aria-busy", "true")
    await waitFor(() =>
      expect(explains().at(-1)?.body).toMatchObject({
        name: "auto",
        budget_used_pct: 85,
      }),
    )
  })

  it("asks the budget used for a tier-down that also names a key", async () => {
    mockApi([
      policy("api-authored", {
        select: [
          {
            when: { budget_used_pct: { gte: 50 }, key_id: "key-1" },
            target: "openai:gpt-5-nano",
          },
          { default: "openai:gpt-5-mini" },
        ],
      }),
    ])
    renderPolicy("api-authored")

    const test = await section("Test")
    expect(
      test.getByRole("textbox", { name: /Budget used/ }),
    ).toBeInTheDocument()
  })

  it("shows the plan once a refresh drops the condition a bad budget was typed for", async () => {
    const tiered = policy("auto", COMBINED)
    mockApi([tiered])
    function Refreshing() {
      const [spec, setSpec] = useState(COMBINED)
      return (
        <>
          <button type="button" onClick={() => setSpec(CHAIN)}>
            refresh
          </button>
          <PolicyTestGroup
            row={{ ...tiered, spec, kind: "policy" }}
            workspaceId={null}
          />
        </>
      )
    }
    const user = userEvent.setup()
    renderPage(<Refreshing />)

    const test = await section("Test")
    await user.type(test.getByRole("textbox", { name: /Budget used/ }), "abc")
    await waitFor(() =>
      expect(test.queryByRole("list", { name: "Tried in order" })).toBeNull(),
    )
    await user.click(screen.getByRole("button", { name: "refresh" }))

    expect(
      await test.findByRole("list", { name: "Tried in order" }),
    ).toBeInTheDocument()
  })

  it("compiles as a chosen key, so its allow-list decides the plan", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi(undefined, undefined, [], {
      keys: [
        apiKey({
          id: "key-9",
          key_name: "anthropic-only",
          allowed_models: ["anthropic:*"],
        }),
      ],
    })
    renderPolicy("fast")

    const test = await section("Test")
    await user.click(await test.findByRole("button", { name: /As API key/ }))
    await user.click(
      await screen.findByRole("option", { name: "anthropic-only" }),
    )

    // The allow-list rides along: the endpoint evaluates `key_id` against
    // `when.key_id` conditions and reads no allow-list of its own.
    await waitFor(() =>
      expect(
        calls
          .filter((call) =>
            call.url.endsWith(`${API_ROOT}/routing/policies/explain`),
          )
          .at(-1)?.body,
      ).toMatchObject({
        name: "fast",
        key_id: "key-9",
        allowed_models: ["anthropic:*"],
      }),
    )
  })

  it("shows a weighted policy's split, which needs no request to know", async () => {
    mockApi(undefined, undefined, [], {
      explain: {
        ...EXPLAINED,
        selection_reason: "router:weighted",
        router_backend: "weighted",
        router_weights: {
          "openai:gpt-5": 80,
          "anthropic:claude-sonnet-4-5": 20,
        },
        candidates: [
          {
            position: 1,
            instance: "openai",
            model: "gpt-5",
            selection_reason: "router:weighted",
            dispatch_model: "openai:gpt-5",
          },
        ],
        dropped: [],
      },
    })
    renderPolicy("fast")

    const test = await section("Test")
    expect(await test.findByText(/Traffic split:/)).toHaveTextContent("80%")
    expect(test.getByText(/router weighted/)).toBeInTheDocument()
  })

  it("says when this build has no router the policy names", async () => {
    mockApi(undefined, undefined, [], {
      explain: {
        ...EXPLAINED,
        router_backend: "cheapest",
        selection_reason: "default",
        dropped: [],
      },
    })
    renderPolicy("fast")

    const test = await section("Test")
    expect(
      await test.findByText(/This build has no router named cheapest/),
    ).toBeInTheDocument()
  })

  it("says so when no model is left", async () => {
    mockApi(undefined, undefined, [], {
      explain: { ...EXPLAINED, candidates: [], selection_reason: "none" },
    })
    renderPolicy("fast")

    const test = await section("Test")
    expect(
      await test.findByText("No model can serve this policy."),
    ).toBeInTheDocument()
  })

  it("asks the tenant surface, in the selected workspace", async () => {
    const { calls } = mockApi([], undefined, [], {
      context: adminContext(),
      memberPolicies: [policy("tenant-fast", CHAIN)],
    })
    renderInWorkspace(
      <PolicyDetailPage name="tenant-fast" />,
      "/routing/tenant-fast",
    )

    await (await section("Test")).findByText(/gpt-5-mini · OpenAI/)
    const sent = calls.find((call) =>
      call.url.endsWith(
        `${API_ROOT}/organizations/me/routing-policies/explain`,
      ),
    )
    expect(sent?.body).toMatchObject({
      name: "tenant-fast",
      workspace_id: expect.any(String),
    })
  })
})

describe("PolicyDetailPage for an organization admin", () => {
  it("writes an admin's edit back to the row's own workspace", async () => {
    const OTHER_WORKSPACE = "55555555-5555-5555-5555-555555555555"
    const { calls } = mockApi([], null, [], {
      context: adminContext(),
      memberPolicies: [
        policy("elsewhere", CHAIN, { workspace_id: OTHER_WORKSPACE }),
      ],
    })
    const user = userEvent.setup()
    renderInWorkspace(
      <PolicyDetailPage name="elsewhere" />,
      "/routing/elsewhere",
    )

    await user.click(
      await screen.findByRole("button", { name: "Remove backup 1" }),
    )
    await save(user, "Save fallback chain")

    const written = calls.find(
      (call) =>
        call.method === "POST" &&
        call.url.includes(`${API_ROOT}/organizations/me/routing-policies`),
    )
    expect(written?.body).toMatchObject({ workspace_id: OTHER_WORKSPACE })
  })
})
