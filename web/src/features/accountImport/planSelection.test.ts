import { describe, expect, it } from "vitest"
import {
  budgetItem,
  importPlan,
  keyItem,
  managementPlan,
  providerKeyItem,
  REGULAR_TOKEN,
} from "@/tests/accountImport"
import {
  actionLabel,
  buildApplyRequest,
  hasConnectedProviders,
  initialFallback,
  initialSelection,
  leavesNoRoute,
  outcomeLine,
  reviewFooter,
  routeOf,
  samePlanContent,
  selectionCounts,
  toggleItem,
  unacknowledgedRows,
  usableSecrets,
} from "./planSelection"

describe("planSelection", () => {
  it("starts from the rows the plan pre-selects, never an unselectable one", () => {
    const plan = importPlan({
      items: [
        keyItem("a"),
        keyItem("b", {
          selectable: false,
          default_selected: false,
          already_imported: true,
        }),
        providerKeyItem("bedrock", {
          selectable: false,
          default_selected: false,
        }),
      ],
    })
    expect([...initialSelection(plan)]).toEqual(["key:a"])
  })

  it("deselects a key's budget with it and selects the key with its budget", () => {
    const plan = importPlan()
    const all = initialSelection(plan)
    const withoutKey = toggleItem(plan, all, "key:prod-backend", false)
    expect(withoutKey.has("budget:prod-backend")).toBe(false)
    const budgetOnly = toggleItem(plan, withoutKey, "budget:prod-backend", true)
    expect([...budgetOnly].sort()).toEqual([
      "budget:prod-backend",
      "key:prod-backend",
    ])
  })

  it("counts a provider key only once a secret is pasted for it", () => {
    const plan = managementPlan()
    const selection = initialSelection(plan)
    expect(selectionCounts(plan, selection, {}).providerKeys).toBe(0)
    expect(
      selectionCounts(plan, selection, { "provider_key:openai": " sk-proj " })
        .providerKeys,
    ).toBe(1)
  })

  it("labels the primary with a verb and its main noun", () => {
    expect(actionLabel({ keys: 14, budgets: 9, providerKeys: 2 }, false)).toBe(
      "Create 14 keys",
    )
    expect(actionLabel({ keys: 0, budgets: 1, providerKeys: 1 }, false)).toBe(
      "Create 1 limit",
    )
    expect(actionLabel({ keys: 0, budgets: 0, providerKeys: 2 }, false)).toBe(
      "Add 2 provider keys",
    )
    expect(actionLabel({ keys: 0, budgets: 0, providerKeys: 0 }, false)).toBe(
      "",
    )
    // A routing-only visit.
    expect(actionLabel({ keys: 0, budgets: 0, providerKeys: 0 }, true)).toBe(
      "Connect OpenRouter",
    )
  })

  it("summarizes the press in counts and its route, the label kept short", () => {
    const plan = importPlan()
    const state = reviewFooter(
      plan,
      initialSelection(plan),
      {},
      initialFallback(plan),
      new Set(),
    )
    expect(state).toEqual({
      isDisabled: false,
      isEmpty: false,
      label: "Create 1 key",
      summary: "Creates 1 key · 1 limit · OpenRouter route",
      tone: "default",
    })
  })

  it("warns in the footer when the keys would reach no model", () => {
    const plan = importPlan()
    const fallback = { ...initialFallback(plan), enabled: false }
    expect(routeOf(plan, fallback)).toBe("keys_only")
    expect(leavesNoRoute(plan, fallback, {})).toBe(true)
    const state = reviewFooter(
      plan,
      initialSelection(plan),
      {},
      fallback,
      new Set(),
    )
    expect(state.tone).toBe("warning")
    expect(state.summary).toBe("Creates 1 key · 1 limit · No model route yet")
    expect(state.isDisabled).toBe(false)
  })

  it("says only the route on a visit that only connects OpenRouter", () => {
    const plan = importPlan()
    const state = reviewFooter(
      plan,
      new Set(),
      {},
      initialFallback(plan),
      new Set(),
    )
    expect(state.label).toBe("Connect OpenRouter")
    expect(state.summary).toBe("Connects OpenRouter for requests")
  })

  it("offers connected providers as the route only when the workspace reaches a model", () => {
    const connected = {
      ...importPlan().fallback,
      connected_providers: ["openai"],
    }
    // Connected somewhere is not enough: the destination must reach a model.
    const unreached = importPlan({ fallback: connected, reachable_now: null })
    expect(hasConnectedProviders(unreached)).toBe(false)
    expect(routeOf(unreached, initialFallback(unreached))).toBe("openrouter")
    const reached = importPlan({
      fallback: connected,
      reachable_now: {
        model: "openai/gpt-4o-mini",
        provider: "openai",
        priced: true,
      },
    })
    expect(hasConnectedProviders(reached)).toBe(true)
    expect(routeOf(reached, initialFallback(reached))).toBe("providers")
    expect(hasConnectedProviders(importPlan())).toBe(false)
  })

  it("sends a restricted provider key only once organization-wide access is allowed", () => {
    const base = providerKeyItem("openai")
    const restricted = providerKeyItem("openai", {
      provider_key: base.provider_key
        ? { ...base.provider_key, restrictions_dropped: ["workspace"] }
        : null,
    })
    const plan = importPlan({ items: [keyItem("a"), restricted] })
    const secrets = { "provider_key:openai": "sk-proj" }
    expect(usableSecrets(plan, secrets, new Set())).toEqual({})
    const fallback = initialFallback(plan)
    const withoutAck = buildApplyRequest({
      plan,
      selection: initialSelection(plan),
      secrets,
      fallback,
      token: REGULAR_TOKEN,
      acknowledged: new Set(),
    })
    expect(withoutAck.provider_key_secrets).toEqual({})
    expect(withoutAck.acknowledged_restrictions).toBeUndefined()
    const withAck = buildApplyRequest({
      plan,
      selection: initialSelection(plan),
      secrets,
      fallback,
      token: REGULAR_TOKEN,
      acknowledged: new Set(["provider_key:openai"]),
    })
    expect(withAck.provider_key_secrets).toEqual({
      "provider_key:openai": "sk-proj",
    })
    expect(withAck.acknowledged_restrictions).toEqual(["provider_key:openai"])
  })

  it("holds the press while a dedicated fallback key is unchecked", () => {
    const plan = managementPlan({ reachable_now: null })
    const fallback = initialFallback(plan)
    expect(fallback).toMatchObject({ enabled: true, keySource: "dedicated" })
    const state = reviewFooter(
      plan,
      initialSelection(plan),
      {},
      fallback,
      new Set(),
    )
    expect(state.isDisabled).toBe(true)
    expect(state.summary).toBe(
      "Add a regular OpenRouter key, or pick another route.",
    )
    const checked = reviewFooter(
      plan,
      initialSelection(plan),
      {},
      {
        ...fallback,
        dedicatedKey: "pasted-routing-key",
        dedicatedCheck: {
          kind: "regular",
          label: "sk-or-v1-9c…9c4d",
          usable_for_fallback: true,
          limit_usd: null,
          reset: null,
        },
      },
      new Set(),
    )
    expect(checked.isDisabled).toBe(false)
  })

  it("builds the apply request with secrets only for selected pasteable rows", () => {
    const plan = importPlan({
      items: [
        keyItem("a"),
        budgetItem("a"),
        providerKeyItem("openai"),
        providerKeyItem("anthropic"),
      ],
    })
    const selection = toggleItem(
      plan,
      initialSelection(plan),
      "provider_key:anthropic",
      false,
    )
    const request = buildApplyRequest({
      plan,
      selection,
      secrets: {
        "provider_key:openai": "sk-proj-1",
        "provider_key:anthropic": "sk-ant-1",
      },
      fallback: initialFallback(plan),
      token: REGULAR_TOKEN,
      acknowledged: new Set(),
    })
    expect(request).toEqual({
      plan_id: plan.plan_id,
      selected_item_ids: ["key:a", "budget:a", "provider_key:openai"],
      provider_key_secrets: { "provider_key:openai": "sk-proj-1" },
      fallback: { enabled: true, key_source: "pasted", api_key: REGULAR_TOKEN },
    })
  })

  it("sends the fallback off when the organization already has one", () => {
    const plan = importPlan({
      fallback: { ...importPlan().fallback, already_configured: true },
    })
    const request = buildApplyRequest({
      plan,
      selection: initialSelection(plan),
      secrets: {},
      fallback: { ...initialFallback(plan), enabled: true },
      token: REGULAR_TOKEN,
      acknowledged: new Set(),
    })
    expect(request.fallback).toEqual({ enabled: false })
  })

  it("states the outcome in one sentence, keys and limits in the workspace", () => {
    expect(
      outcomeLine(
        { keys: 2, budgets: 1, providerKeys: 0 },
        "Default workspace",
        false,
      ),
    ).toBe("Create 2 keys and 1 spend limit in Default workspace.")
    expect(
      outcomeLine(
        { keys: 1, budgets: 0, providerKeys: 1 },
        "Default workspace",
        false,
      ),
    ).toBe("Create 1 key in Default workspace and 1 provider key.")
    expect(
      outcomeLine({ keys: 0, budgets: 0, providerKeys: 0 }, "W", false),
    ).toBe("")
    expect(
      outcomeLine({ keys: 0, budgets: 0, providerKeys: 0 }, "W", true),
    ).toBe("Connect OpenRouter.")
  })

  it("names a pasted restricted key that still waits for its allowance", () => {
    const base = providerKeyItem("openai")
    const restricted = providerKeyItem("openai", {
      provider_key: base.provider_key
        ? { ...base.provider_key, restrictions_dropped: ["workspace"] }
        : null,
    })
    const plan = importPlan({ items: [keyItem("a"), restricted] })
    const selection = initialSelection(plan)
    const secrets = { "provider_key:openai": "sk-proj" }
    expect(unacknowledgedRows(plan, selection, {}, new Set())).toEqual([])
    expect(
      unacknowledgedRows(plan, selection, secrets, new Set()).map(
        (item) => item.id,
      ),
    ).toEqual(["provider_key:openai"])
    expect(
      unacknowledgedRows(
        plan,
        selection,
        secrets,
        new Set(["provider_key:openai"]),
      ),
    ).toEqual([])
    const state = reviewFooter(
      plan,
      selection,
      secrets,
      initialFallback(plan),
      new Set(),
    )
    expect(state.isDisabled).toBe(true)
    expect(state.tone).toBe("warning")
  })

  it("keeps choices across scans only when the plan reads the same", () => {
    const plan = importPlan()
    expect(samePlanContent(plan, { ...plan, plan_id: "other" })).toBe(true)
    expect(
      samePlanContent(
        plan,
        importPlan({ items: [...plan.items, keyItem("research-bot")] }),
      ),
    ).toBe(false)
    expect(
      samePlanContent(
        plan,
        importPlan({
          reachable_now: {
            model: "openai/gpt-4o-mini",
            provider: "openai",
            priced: true,
          },
        }),
      ),
    ).toBe(false)
  })

  it("starts the choices over when a row's limit or restrictions changed, but not its usage", () => {
    const plan = importPlan()
    const withBudget = (change: Record<string, unknown>) =>
      importPlan({
        items: plan.items.map((item) =>
          item.budget
            ? { ...item, budget: { ...item.budget, ...change } }
            : item,
        ),
      })
    expect(samePlanContent(plan, withBudget({ used_usd: "40.00" }))).toBe(true)
    expect(samePlanContent(plan, withBudget({ limit_usd: "80.00" }))).toBe(
      false,
    )
    const provider = importPlan({ items: [providerKeyItem("openai")] })
    const restricted = importPlan({
      items: [
        providerKeyItem("openai", {
          provider_key: {
            source_provider: "openai",
            provider: "openai",
            fit: "pasteable",
            name: "Production openai key",
            label: "sk-...3f9a",
            allowed_models: [],
            restrictions_dropped: ["users"],
          },
        }),
      ],
    })
    expect(samePlanContent(provider, restricted)).toBe(false)
  })
})
