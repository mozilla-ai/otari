// Builders for the Import from OpenRouter shapes: a whole plan, its rows and
// an apply's result, each filled in full so a test names only what it is about.

import type {
  CreatedImportedKey,
  ImportPlan,
  ImportPlanItem,
  ImportResult,
} from "@/client"

export const WORKSPACE_ID = "11111111-1111-1111-1111-111111111111"
export const REGULAR_TOKEN = "sk-or-v1-regular-demo-a1b2"
export const MANAGEMENT_TOKEN = "sk-or-v1-mgmt-demo-77aa"

function item(fields: Partial<ImportPlanItem> & Pick<ImportPlanItem, "id">) {
  return {
    kind: "key",
    status: "moves_as_is",
    title: fields.id,
    source_workspace: null,
    selectable: true,
    default_selected: true,
    depends_on: [],
    already_imported: false,
    existing_target_id: null,
    key: null,
    budget: null,
    provider_key: null,
    workspace: null,
    setting: null,
    ...fields,
  } satisfies ImportPlanItem
}

export function keyItem(
  name: string,
  fields: Partial<ImportPlanItem> = {},
): ImportPlanItem {
  return item({
    id: `key:${name}`,
    kind: "key",
    status: "moves_as_is",
    title: name,
    key: {
      name,
      label: "sk-or-v1-a1…a1b2",
      expires_at: null,
      expiry_clamped: false,
      expired: false,
    },
    ...fields,
  })
}

export function budgetItem(keyName: string): ImportPlanItem {
  return item({
    id: `budget:${keyName}`,
    kind: "budget",
    status: "moves_with_change",
    title: `$50/month on ${keyName}`,
    depends_on: [`key:${keyName}`],
    budget: {
      key_item_id: `key:${keyName}`,
      limit_usd: "50.00",
      reset: "monthly",
      used_usd: "31.20",
      includes_byok: false,
    },
  })
}

export function providerKeyItem(
  provider: string,
  fields: Partial<ImportPlanItem> = {},
): ImportPlanItem {
  return item({
    id: `provider_key:${provider}`,
    kind: "provider_key",
    status: "needs_you",
    title: provider,
    provider_key: {
      source_provider: provider,
      provider,
      fit: "pasteable",
      name: `Production ${provider} key`,
      label: "sk-...3f9a",
      allowed_models: [],
    },
    ...fields,
  })
}

function settingItem(
  topic: NonNullable<ImportPlanItem["setting"]>["topic"],
  title: string,
): ImportPlanItem {
  return item({
    id: `setting:${topic}`,
    kind: "setting",
    status: "stays_behind",
    title,
    selectable: false,
    default_selected: false,
    setting: { topic, credits_usd: null },
  })
}

export function importPlan(fields: Partial<ImportPlan> = {}): ImportPlan {
  return {
    plan_id: "22222222-2222-2222-2222-222222222222",
    expires_at: "2026-12-10T16:30:00Z",
    workspace_id: WORKSPACE_ID,
    pricing_required: false,
    reachable_now: null,
    token: { kind: "regular", scope: "key", label: "sk-or-v1-a1…a1b2" },
    coverage: {
      read: [{ entity: "keys", count: 1, workspace: null }],
      not_read: [{ entity: "presets", reason: "needs_management_key" }],
    },
    items: [
      keyItem("prod-backend"),
      budgetItem("prod-backend"),
      settingItem("credits", "Credits"),
    ],
    fallback: {
      already_configured: false,
      pasted_key_usable: true,
      pasted_key: {
        label: "sk-or-v1-a1…a1b2",
        limit_usd: "50.00",
        reset: "monthly",
      },
    },
    ...fields,
  }
}

export function managementPlan(fields: Partial<ImportPlan> = {}): ImportPlan {
  return importPlan({
    plan_id: "33333333-3333-3333-3333-333333333333",
    token: {
      kind: "management",
      scope: "organization",
      label: "sk-or-v1-77…77aa",
    },
    coverage: {
      read: [
        { entity: "keys", count: 2, workspace: "Default" },
        { entity: "keys", count: 1, workspace: "Research" },
      ],
      not_read: [],
    },
    items: [
      keyItem("prod-backend"),
      keyItem("research-bot", { source_workspace: "Research" }),
      budgetItem("prod-backend"),
      providerKeyItem("openai"),
      settingItem("members", "Members"),
    ],
    fallback: {
      already_configured: false,
      pasted_key_usable: false,
      pasted_key: null,
      connected_providers: ["openai"],
    },
    reachable_now: {
      model: "openai/gpt-4o-mini",
      provider: "openai",
      priced: true,
    },
    ...fields,
  })
}

export function createdKey(
  fields: Partial<CreatedImportedKey> = {},
): CreatedImportedKey {
  return {
    item_id: "key:prod-backend",
    key_id: "44444444-4444-4444-4444-444444444444",
    name: "prod-backend",
    secret: "tk-secret-prod-backend",
    replaces_label: "sk-or-v1-a1…a1b2",
    workspace_id: WORKSPACE_ID,
    budget_id: null,
    ...fields,
  }
}

export function importResult(fields: Partial<ImportResult> = {}): ImportResult {
  return {
    run_id: "22222222-2222-2222-2222-222222222222",
    status: "applied",
    created_keys: [createdKey()],
    results: [],
    fallback: {
      outcome: "created",
      provider_key_id: "55555555-5555-5555-5555-555555555555",
      label: "sk-or-v1-a1…a1b2",
      message: null,
    },
    test: {
      key_item_id: "key:prod-backend",
      model: "openai/gpt-4o-mini",
      priced: true,
      pricing_required: false,
      existing_key: false,
      only_route: false,
    },
    remaining: [],
    ...fields,
  }
}

/** A completion that passed: what most test calls answer. */
const COMPLETION = {
  choices: [{ message: { role: "assistant", content: "ok" } }],
  usage: { cost_usd: "0.000400" },
}

/** A JSON response, for a test that stubs `fetch` for the test call. */
export function completionResponse(
  body: unknown = COMPLETION,
  {
    status = 200,
    provider = "OpenRouter (imported)",
    headers = {},
  }: {
    status?: number
    provider?: string
    headers?: Record<string, string>
  } = {},
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Otari-Provider": provider,
      ...headers,
    },
  })
}
