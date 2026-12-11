import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ImportPlan } from "@/client"
import * as apiClient from "@/shared/api/client"
import {
  budgetItem,
  importPlan,
  importResult,
  keyItem,
  managementPlan,
  providerKeyItem,
  REGULAR_TOKEN,
} from "@/tests/accountImport"
import {
  CREATE,
  IMPORT_ROOT,
  type ImportCall,
  mockImportApi,
  renderImportHub,
  toReview,
} from "@/tests/importDialog"

const OPENROUTER = /^Connect OpenRouter/
const NO_ROUTE = "Don't connect OpenRouter"

function group(name: RegExp) {
  return screen.getByRole("button", { name })
}

function applied(calls: readonly ImportCall[]) {
  return calls.find((call) => call.path === `${IMPORT_ROOT}/apply`)?.body
}

/** The dialog on Review for `plan`, every scan reading it. */
async function review(plan: ImportPlan, apply?: () => Promise<unknown>) {
  const calls = mockImportApi({ plan: () => plan, apply })
  const user = userEvent.setup()
  await renderImportHub()
  await toReview(user)
  return { calls, user }
}

const imported = {
  already_imported: true,
  selectable: false,
  default_selected: false,
} as const

beforeEach(() => {
  vi.clearAllMocks()
})
afterEach(() => {
  vi.restoreAllMocks()
})

describe("Review", () => {
  it("starts a group too large to draw at once collapsed", async () => {
    const keys = Array.from({ length: 201 }, (_, i) => keyItem(`key-${i}`))
    await review(importPlan({ items: keys }))
    expect(group(/^Moves as is ?\(201\)/)).toHaveAttribute(
      "aria-expanded",
      "false",
    )
    expect(screen.queryByText("key-0")).not.toBeInTheDocument()
  })

  it("leads with the outcome and what was found, then counted groups with the first one open", async () => {
    await review(importPlan())
    expect(
      screen.getByRole("heading", {
        name: "Create 1 key and 1 spend limit in Default workspace.",
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Found 1 key and its $50/month limit."),
    ).toBeInTheDocument()
    expect(screen.getByRole("radiogroup")).toBeInTheDocument()
    expect(group(/^Moves with a change ?\(1\)/)).toHaveAttribute(
      "aria-expanded",
      "true",
    )
    // What stays is named without opening the group.
    const stays = group(/^Stays at OpenRouter ?\(1\)/)
    expect(stays).toHaveAttribute("aria-expanded", "false")
    expect(stays).toHaveTextContent("Credits")
    expect(
      screen.queryByRole("button", { name: /^Moves as is/ }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByText("Creates 1 key · 1 limit · OpenRouter route"),
    ).toBeInTheDocument()
  })

  it("shows a key and its limit as one row, and drops the limit with its key", async () => {
    const { user } = await review(importPlan())
    expect(
      screen.getByText(/\$50\/month limit kept\. Usage restarts at \$0 today/),
    ).toHaveTextContent("(was $31.20 at OpenRouter).")

    // Unchecked, the limit says only that it stays out.
    await user.click(screen.getByRole("checkbox", { name: "$50/month limit" }))
    expect(screen.getByText("Not imported.")).toBeInTheDocument()
    expect(screen.queryByText(/limit kept/)).not.toBeInTheDocument()
    await user.click(screen.getByRole("checkbox", { name: "$50/month limit" }))

    await user.click(screen.getByRole("checkbox", { name: "prod-backend" }))
    expect(
      screen.getByRole("checkbox", { name: "$50/month limit" }),
    ).not.toBeChecked()
    expect(group(/^Moves with a change/)).toHaveTextContent("0 of 1")
    // Routing alone is still something to apply.
    expect(
      screen.getByRole("button", { name: "Connect OpenRouter" }),
    ).toBeEnabled()
    expect(
      screen.getByRole("heading", { name: "Connect OpenRouter." }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("radio", { name: NO_ROUTE }))
    expect(screen.getByRole("button", { name: "Create keys" })).toBeDisabled()
    expect(screen.getByText("Select at least one key.")).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { name: "Nothing selected yet." }),
    ).toBeInTheDocument()
  })

  it("says on the row when a limit also counts calls on provider keys", async () => {
    // The fixture's limit, like OpenRouter's, leaves BYOK calls out.
    await review(importPlan())
    expect(
      screen.getByText(/It also counts calls on your own provider keys/),
    ).toBeVisible()
  })

  it("applies the chosen rows with the pasted key as the routing key", async () => {
    const deadline = vi.spyOn(AbortSignal, "timeout")
    const plan = importPlan()
    const { calls, user } = await review(plan)
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))
    await screen.findByRole("heading", { name: "Save your keys" })
    expect(applied(calls)).toEqual({
      plan_id: plan.plan_id,
      selected_item_ids: ["key:prod-backend", "budget:prod-backend"],
      provider_key_secrets: {},
      fallback: {
        enabled: true,
        key_source: "pasted",
        api_key: REGULAR_TOKEN,
      },
    })
    // The scan and the apply outlast the 30s default: an apply the browser
    // gave up on would still mint keys whose secrets nobody then sees.
    expect(
      deadline.mock.calls.filter(
        ([ms]) => ms === apiClient.LONG_REQUEST_TIMEOUT_MS,
      ),
    ).toHaveLength(2)
  })

  it("turns on only the OpenRouter route on a revisit where every key is in Otari", async () => {
    const plan = importPlan({
      items: [keyItem("prod-backend", imported)],
      fallback: {
        ...importPlan().fallback,
      },
    })
    const { calls, user } = await review(plan)
    expect(
      screen.getByRole("heading", { name: "Connect OpenRouter." }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Connects OpenRouter for requests"),
    ).toBeInTheDocument()
    // Without the route there is nothing to do, and the way out says so.
    await user.click(screen.getByRole("radio", { name: NO_ROUTE }))
    expect(
      screen.getByRole("heading", {
        name: "Everything here is already in Otari.",
      }),
    ).toBeInTheDocument()
    // Said once: the headline, and View API keys as the one way on.
    expect(
      screen.getAllByText("Everything here is already in Otari."),
    ).toHaveLength(1)
    expect(screen.queryByRole("link", { name: "View API keys" })).toBeNull()
    expect(
      screen.getByRole("button", { name: "View API keys" }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("radio", { name: OPENROUTER }))
    await user.click(group(/^Already in Otari ?\(1\)/))
    expect(
      screen.getByText(
        "Already in Otari from an earlier import. Nothing changes.",
      ),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Connect OpenRouter" }))
    await vi.waitFor(() =>
      expect(applied(calls)).toEqual({
        plan_id: plan.plan_id,
        selected_item_ids: [],
        provider_key_secrets: {},
        fallback: {
          enabled: true,
          key_source: "pasted",
          api_key: REGULAR_TOKEN,
        },
      }),
    )
  })

  it("offers View API keys as the way out when nothing is left to do", async () => {
    const { user } = await review(
      importPlan({
        items: [keyItem("prod-backend", imported)],
        fallback: {
          ...importPlan().fallback,
          already_configured: true,
        },
      }),
    )
    expect(
      screen.getByRole("heading", {
        name: "Everything here is already in Otari.",
      }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "View API keys" }))
    expect(await screen.findByTestId("location")).toHaveTextContent("/keys")
  })

  it("counts only the rows that can be chosen beside a group", async () => {
    const { user } = await review(
      importPlan({
        items: [
          keyItem("prod-backend"),
          budgetItem("prod-backend"),
          keyItem("research", {
            id: "workspace:research",
            kind: "workspace",
            status: "moves_with_change",
            title: "Research",
            key: null,
            selectable: false,
            default_selected: false,
            workspace: {
              name: "Research",
              key_count: 1,
            },
          }),
        ],
      }),
    )
    // Everything that can be chosen is: no "1 of 2" for a read-only row.
    expect(group(/^Moves with a change/)).not.toHaveTextContent(/ of /)
    await user.click(screen.getByRole("checkbox", { name: "prod-backend" }))
    expect(group(/^Moves with a change/)).toHaveTextContent("0 of 1")
  })

  it("offers a provider key as a field to paste, not a box that creates nothing", async () => {
    const { user } = await review(managementPlan())
    await user.click(group(/^Provider keys ?\(1, optional\)/))
    expect(
      screen.queryByRole("checkbox", { name: /^OpenAI/ }),
    ).not.toBeInTheDocument()
    expect(screen.getByText("Creates 2 keys · 1 limit")).toBeInTheDocument()
    await user.type(
      screen.getByLabelText("Paste your OpenAI key (optional)"),
      "sk-proj-secret",
    )
    expect(
      screen.getByText("Creates 2 keys · 1 limit · 1 provider key"),
    ).toBeInTheDocument()
  })

  it("asks to allow organization-wide access before storing a restricted provider key", async () => {
    const { calls, user } = await review(
      managementPlan({
        items: [
          keyItem("prod-backend"),
          providerKeyItem("openai", {
            status: "moves_with_change",
            provider_key: {
              source_provider: "openai",
              provider: "openai",
              fit: "pasteable",
              name: "openai sk-...3f9a",
              label: "sk-...3f9a",
              allowed_models: [],
              restrictions_dropped: ["users", "workspace"],
            },
          }),
        ],
      }),
    )
    const providers = group(/^Provider keys ?\(1, optional\)/)
    expect(providers).toHaveAttribute("aria-expanded", "false")
    await user.click(providers)
    expect(
      screen.getByText(/At OpenRouter only some members could use it/),
    ).toBeInTheDocument()
    await user.type(
      screen.getByLabelText("Paste your OpenAI key (optional)"),
      "sk-proj-secret",
    )
    // A pasted secret without the allowance holds the press and says why.
    expect(screen.getByRole("button", { name: "Create 1 key" })).toBeDisabled()
    expect(
      screen.getByRole("checkbox", { name: "Allow organization-wide access" }),
    ).toHaveAccessibleDescription(
      /Allow organization-wide access, or this OpenAI key isn't stored\./,
    )
    expect(
      screen.getByText(
        "Allow organization-wide access for OpenAI ••••3f9a, or clear its key.",
      ),
    ).toBeInTheDocument()
    await user.click(
      screen.getByRole("checkbox", { name: "Allow organization-wide access" }),
    )
    expect(
      screen.getByText("Creates 1 key · 1 provider key"),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))
    await vi.waitFor(() =>
      expect(applied(calls)).toMatchObject({
        provider_key_secrets: { "provider_key:openai": "sk-proj-secret" },
        acknowledged_restrictions: ["provider_key:openai"],
      }),
    )
  })

  it("leaves an expired key's limit behind with it, named once", async () => {
    const { user } = await review(
      importPlan({
        items: [
          keyItem("prod-backend"),
          keyItem("old-key", {
            status: "stays_behind",
            selectable: false,
            default_selected: false,
            key: {
              name: "old-key",
              label: "sk-or-v1-0…0000",
              expires_at: "2026-01-01T00:00:00Z",
              expiry_clamped: false,
              expired: true,
            },
          }),
          {
            ...budgetItem("old-key"),
            title: "old-key",
            status: "stays_behind",
            selectable: false,
            default_selected: false,
          },
        ],
      }),
    )
    const stays = group(/^Stays at OpenRouter ?\(1\)/)
    expect(stays).toHaveTextContent("old-key")
    await user.click(stays)
    expect(
      screen.getByText(
        "Expired at OpenRouter, so it is not imported, and neither is its limit.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Usage restarts at \$0/)).not.toBeInTheDocument()
  })

  it("counts only the selected keys an OpenRouter workspace sends", async () => {
    const fromTeam = { source_workspace: "team" }
    const { user } = await review(
      importPlan({
        items: [
          keyItem("prod-backend", fromTeam),
          keyItem("research", fromTeam),
          {
            ...keyItem("team"),
            id: "workspace:team",
            kind: "workspace",
            key: null,
            source_workspace: "team",
            selectable: false,
            default_selected: false,
            workspace: {
              name: "team",
              key_count: 2,
            },
          },
        ],
      }),
    )
    expect(screen.getByText(/^2 keys go into/)).toBeInTheDocument()
    await user.click(screen.getByRole("checkbox", { name: /^research/ }))
    expect(screen.getByText(/^1 key goes into/)).toBeInTheDocument()
    await user.click(screen.getByRole("checkbox", { name: /^prod-backend/ }))
    expect(
      screen.getByText("None of its keys move this time."),
    ).toBeInTheDocument()
  })

  it("leaves out an OpenRouter workspace none of whose keys can move", async () => {
    await review(
      importPlan({
        items: [
          keyItem("prod-backend", { source_workspace: "team", ...imported }),
          {
            ...keyItem("team"),
            id: "workspace:team",
            kind: "workspace",
            key: null,
            status: "moves_with_change",
            selectable: false,
            default_selected: false,
            workspace: {
              name: "team",
              key_count: 1,
            },
          },
        ],
      }),
    )
    expect(
      screen.queryByRole("button", { name: /^Moves with a change/ }),
    ).not.toBeInTheDocument()
    expect(group(/^Already in Otari ?\(1\)/)).toBeInTheDocument()
  })

  it("draws a group's rows only once it is opened", async () => {
    const { user } = await review(importPlan())
    const note = /^Otari doesn't move or refund money/
    expect(screen.queryByText(note)).not.toBeInTheDocument()
    await user.click(group(/^Stays at OpenRouter ?\(1\)/))
    expect(screen.getByText(note)).toBeVisible()
  })

  it("drops the outcome under a refusal that needs a new scan", async () => {
    const { user } = await review(importPlan(), async () => {
      throw new apiClient.ApiError(409, "No.", "import_conflict")
    })
    await user.click(screen.getByRole("button", { name: CREATE }))
    await screen.findByText("Another import created some of these first.")
    expect(
      screen.queryByRole("heading", { name: /^Create / }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByText("Found 1 key and its $50/month limit."),
    ).toBeInTheDocument()
  })

  it("says a limit left unchecked on a key imported earlier is not imported", async () => {
    const { user } = await review(
      importPlan({
        items: [
          keyItem("prod-backend", imported),
          {
            ...budgetItem("prod-backend"),
            depends_on: [],
            default_selected: false,
          },
        ],
      }),
    )
    expect(screen.getByText("Not imported.")).toBeInTheDocument()
    expect(screen.queryByText(/limit kept/)).not.toBeInTheDocument()
    expect(
      screen.queryByText(/Its key came over in an earlier import/),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("checkbox", { name: /on prod-backend/ }))
    expect(screen.getByText(/limit kept/)).toBeInTheDocument()
    expect(
      screen.getByText(/Its key came over in an earlier import/),
    ).toBeInTheDocument()
  })

  it("does not call expired keys already in Otari", async () => {
    const { user } = await review(
      importPlan({
        items: [
          keyItem("old-key", {
            status: "stays_behind",
            selectable: false,
            default_selected: false,
            key: {
              name: "old-key",
              label: "sk-or-v1-0…0000",
              expires_at: "2026-01-01T00:00:00Z",
              expiry_clamped: false,
              expired: true,
            },
          }),
        ],
      }),
    )
    await user.click(screen.getByRole("radio", { name: NO_ROUTE }))
    expect(
      screen.getByRole("heading", {
        name: "Nothing can be created from this selection.",
      }),
    ).toBeInTheDocument()
    expect(
      screen.queryByText("Everything here is already in Otari."),
    ).not.toBeInTheDocument()
  })

  it("caps a key imported earlier with its new limit", async () => {
    await review(
      importPlan({
        items: [
          keyItem("prod-backend", imported),
          { ...budgetItem("prod-backend"), depends_on: [] },
        ],
      }),
    )
    expect(
      screen.getByText(/Its key came over in an earlier import/),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Create 1 limit" })).toBeEnabled()
  })

  it("warns before apply when a connected provider's model has no price", async () => {
    await review(
      managementPlan({
        pricing_required: true,
        reachable_now: {
          model: "openai/gpt-4o-mini",
          provider: "openai",
          priced: false,
        },
      }),
    )
    expect(
      screen.getByText(/openai\/gpt-4o-mini has no price/),
    ).toBeInTheDocument()
    const link = screen.getByRole("link", { name: "Providers" })
    expect(
      new URL(link.getAttribute("href") ?? "", "http://x").searchParams.get(
        "override",
      ),
    ).toBe("openai:gpt-4o-mini")
    expect(screen.getByText("Connected now: OpenAI.")).toBeInTheDocument()
  })

  it("keeps the choices through Scan again when the new scan reads the same", async () => {
    const plan = importPlan()
    mockImportApi({
      plan: (scan) => ({ ...plan, plan_id: `plan_${scan}` }),
      apply: async () => {
        throw new apiClient.ApiError(404, "gone", "import_plan_not_found")
      },
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("radio", { name: NO_ROUTE }))
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))
    await user.click(await screen.findByRole("button", { name: "Scan again" }))
    await screen.findByRole("button", { name: "Create 1 key" })
    expect(screen.getByRole("radio", { name: NO_ROUTE })).toBeChecked()
  })

  it("lets a plan the gateway failed to apply be applied again", async () => {
    let attempts = 0
    const { user } = await review(importPlan(), async () => {
      attempts += 1
      if (attempts === 1)
        throw new apiClient.ApiError(500, "Internal server error")
      return importResult()
    })
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))
    expect(
      await screen.findByText("The import didn't finish."),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Scan again" }),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))
    expect(
      await screen.findByRole("heading", { name: "Save your keys" }),
    ).toBeInTheDocument()
  })
})
