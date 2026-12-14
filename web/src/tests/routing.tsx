import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render } from "@testing-library/react"
import type { ReactElement } from "react"
import { vi } from "vitest"

import type {
  ApiKey,
  AutomaticFallback,
  CatalogModelSummary,
  ExplainPolicyResponse,
  OrganizationContext,
  OrganizationMember,
  PolicySpec,
  RoutingPolicyResponse,
} from "@/client"
import { API_ROOT } from "@/shared/api/client"
import type {
  ModelAccessResponse,
  ModelAccessUpdate,
} from "@/shared/api/modelAccess"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  catalogResponse,
  organizationContext,
  organizationMember,
} from "@/tests/fixtures"
import { type TestRouterOptions, withRouter } from "@/tests/router"

// The routing list and a policy's page share one stub gateway, so a write made
// on either is read back by the same list.

export const policy = (
  name: string,
  spec: PolicySpec,
  overrides: Partial<RoutingPolicyResponse> = {},
): RoutingPolicyResponse => ({
  name,
  spec,
  source: "stored",
  user_id: null,
  is_dynamic: false,
  created_at: null,
  updated_at: null,
  ...overrides,
})

export const CHAIN: PolicySpec = {
  select: [{ default: "openai:gpt-5-mini" }],
  on_failure: ["anthropic:claude-haiku-4-5"],
}

/** A policy naming a router backend this build does not have. */
export const UNKNOWN_ROUTER: PolicySpec = {
  select: [
    { router: "cheapest", candidates: ["openai:gpt-5-nano", "openai:gpt-5"] },
    { default: "openai:gpt-5" },
  ],
}

export const WEIGHTED: PolicySpec = {
  select: [
    {
      router: "weighted",
      candidates: ["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
      weights: { "openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30 },
    },
    { default: "openai:gpt-5" },
  ],
}

export const POLICIES: RoutingPolicyResponse[] = [
  policy("fast", CHAIN),
  policy(
    "auto",
    {
      select: [
        { when: { budget_used_pct: { gte: 80 } }, target: "openai:gpt-5-nano" },
        { default: "openai:gpt-5-mini" },
      ],
    },
    { source: "config", is_dynamic: true },
  ),
]

export const USERS = [
  { user_id: "alice", alias: "alice", spend: 0, is_blocked: false },
  { user_id: "u-bob", alias: "bob", spend: 0, is_blocked: false },
  { user_id: "u-carol", alias: "carol", spend: 0, is_blocked: false },
]

// One of the three has a roster row behind them, so the same list exercises both
// halves of the picker's labeling: a person the organization can name, and an
// owner id nobody named, whose id is its name.
export const MEMBERS = [
  organizationMember({
    organization_member_id: "55555555-5555-5555-5555-555555555555",
    user_id: "u-bob",
    attribution_user_id: "u-bob",
    full_name: "Bob Builder",
    role: "member",
  }),
]

/** A plan with one candidate and one left out, what explain answers by default. */
export const EXPLAINED: ExplainPolicyResponse = {
  name: "fast",
  selection_reason: "default",
  is_dynamic: false,
  candidates: [
    {
      position: 1,
      instance: "openai",
      model: "gpt-5-mini",
      selection_reason: "default",
      dispatch_model: "openai:gpt-5-mini",
    },
  ],
  dropped: [
    {
      selector: "anthropic:claude-haiku-4-5",
      reason: "not_allowed",
      detail: "is not in allowed_models for this caller",
    },
  ],
  guardrails: [],
}

export function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

export function mockApi(
  policies: RoutingPolicyResponse[] = POLICIES,
  guardrailsUrl: string | null = "http://guardrails:8000",
  aliases: {
    name: string
    target: string
    source: string
    user_id: string | null
  }[] = [],
  opts: {
    // The caller's membership context, an operator's by default: the page picks
    // its list read off `deployment_operator`, and most tests here are about
    // the management view.
    context?: OrganizationContext
    // What /api/v1/organizations/me/routing-policies answers, for member tests.
    memberPolicies?: RoutingPolicyResponse[]
    // What /api/v1/organizations/me/aliases answers, its sibling.
    memberAliases?: {
      name: string
      target: string
      source: string
      user_id: string | null
      workspace_id?: string
    }[]
    // What a delete of a deployment-wide policy answers, for the error path.
    deleteBody?: { status: number; detail: string }
    // The same for a save, which is the path the form's own banner reports.
    saveBody?: { status: number; detail: string }
    // The organization roster, which is what names a person behind an owner id.
    members?: OrganizationMember[]
    // Owner ids whose *first* policy write is refused. N scopes are N writes, so
    // the retry has to be able to succeed for the one that failed while leaving
    // the ones that landed alone.
    refuseFirstWriteFor?: string[]
    // What the model catalog answers, matched on a search term the way the
    // server matches it.
    catalog?: CatalogModelSummary[]
    // What /api/v1/organizations/me/automatic-fallbacks answers.
    fallbacks?: AutomaticFallback[]
    // What either surface's policy explain answers.
    explain?: ExplainPolicyResponse
    // What the key read answers, for the Test section's "as this caller" picker.
    keys?: ApiKey[]
    // What either surface's `/model-access` answers, and where a write lands:
    // the stored rules move with it, like the policy list. `readError` and
    // `writeError` refuse that one verb with a status and detail.
    modelAccess?: ModelAccessResponse
    modelAccessReadError?: { status: number; detail: string }
    modelAccessWriteError?: { status: number; detail: string }
  } = {},
) {
  let list = [...policies]
  let aliasList = [...aliases]
  let memberList = [...(opts.memberPolicies ?? [])]
  let memberAliasList = [...(opts.memberAliases ?? [])]
  const refuseOnce = new Set(opts.refuseFirstWriteFor ?? [])
  let access: ModelAccessResponse = opts.modelAccess ?? { models: [] }
  const calls: { url: string; method: string; body: unknown }[] = []
  const spy = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()
      const body =
        init?.body === undefined ? undefined : JSON.parse(String(init.body))
      calls.push({ url, method, body })

      if (url.includes("/model-access")) {
        const refusal =
          method === "PUT"
            ? opts.modelAccessWriteError
            : opts.modelAccessReadError
        if (refusal) {
          return new Response(JSON.stringify({ detail: refusal.detail }), {
            status: refusal.status,
            headers: { "Content-Type": "application/json" },
          })
        }
        if (method === "PUT") {
          const update = body as ModelAccessUpdate
          const name = decodeURIComponent(
            url.split("/model-access")[0].split("/").pop() ?? "",
          )
          const entries = new Map(
            access.models.map((entry) => [entry.selector, entry]),
          )
          for (const entry of update.models) {
            const previous = entries.get(entry.selector)?.allowed_policies ?? []
            entries.set(entry.selector, {
              ...entry,
              allowed_policies:
                entry.access === "policy_only"
                  ? [...new Set([...previous, name])]
                  : [],
            })
          }
          access = { models: [...entries.values()] }
        }
        return jsonResponse(access)
      }
      if (
        url.endsWith(`${API_ROOT}/organizations/me/routing-policies/explain`) ||
        url.endsWith(`${API_ROOT}/routing/policies/explain`)
      ) {
        return jsonResponse(opts.explain ?? EXPLAINED)
      }
      if (url.includes(`${API_ROOT}/organizations/me/routing-policies`)) {
        if (method === "POST") {
          const row = policy(body.name, body.spec)
          memberList = [
            ...memberList.filter((item) => item.name !== row.name),
            row,
          ]
          return jsonResponse(row)
        }
        if (method === "DELETE") {
          const name = decodeURIComponent(
            url.split("?")[0].split("/").pop() ?? "",
          )
          memberList = memberList.filter((item) => item.name !== name)
          return new Response(null, { status: 204 })
        }
        return jsonResponse(memberList)
      }
      if (url.includes(`${API_ROOT}/organizations/me/aliases`)) {
        if (method === "POST") {
          const row = {
            name: body.name as string,
            target: body.target as string,
            source: "stored",
            user_id: null,
            workspace_id: body.workspace_id as string | undefined,
          }
          memberAliasList = [
            ...memberAliasList.filter((item) => item.name !== row.name),
            row,
          ]
          return jsonResponse(row)
        }
        if (method === "DELETE") {
          const name = decodeURIComponent(
            url.split("?")[0].split("/").pop() ?? "",
          )
          memberAliasList = memberAliasList.filter((item) => item.name !== name)
          return new Response(null, { status: 204 })
        }
        return jsonResponse(memberAliasList)
      }
      if (url.includes(`${API_ROOT}/organizations/me/automatic-fallbacks`)) {
        return jsonResponse({ window_days: 30, models: opts.fallbacks ?? [] })
      }
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse(opts.context ?? organizationContext())
      }
      // The user picker's roster read, which names the person behind an owner
      // id. Paged, like the real endpoint: `fetchAllPaged` reads `data`, so a
      // bare array here throws rather than answering an empty roster.
      if (url.includes(`${API_ROOT}/organizations/me/members`)) {
        const members = opts.members ?? []
        return jsonResponse({ data: members, count: members.length })
      }
      if (url.includes(`${API_ROOT}/routing/policies`)) {
        if (method === "POST") {
          const scope = (body.user_id ?? null) as string | null
          if (scope !== null && refuseOnce.has(scope)) {
            refuseOnce.delete(scope)
            return new Response(
              JSON.stringify({ detail: `No room for ${scope}` }),
              { status: 409, headers: { "Content-Type": "application/json" } },
            )
          }
          if (opts.saveBody) {
            // Not `jsonResponse`, which is a 200 by construction.
            return new Response(
              JSON.stringify({ detail: opts.saveBody.detail }),
              {
                status: opts.saveBody.status,
                headers: { "Content-Type": "application/json" },
              },
            )
          }
          // An upsert, like the real endpoint: appending would put two rows under
          // one name and scope, which is a state the API cannot produce. And
          // `rename_from` moves the row rather than keying on `name`, so the old
          // name has to leave the list; a mock that only added the new one would
          // pass a test that the real API would fail.
          const row = policy(body.name, body.spec, {
            user_id: body.user_id ?? null,
          })
          const vacated: string[] = [
            row.name,
            ...(body.rename_from ? [body.rename_from as string] : []),
          ]
          list = [
            ...list.filter(
              (item) =>
                item.user_id !== row.user_id || !vacated.includes(item.name),
            ),
            row,
          ]
          return jsonResponse(row)
        }
        if (method === "DELETE") {
          if (opts.deleteBody) {
            // Not `jsonResponse`, which is a 200 by construction.
            return new Response(
              JSON.stringify({ detail: opts.deleteBody.detail }),
              {
                status: opts.deleteBody.status,
                headers: { "Content-Type": "application/json" },
              },
            )
          }
          const name = decodeURIComponent(
            url.split("?")[0].split("/").pop() ?? "",
          )
          list = list.filter((item) => item.name !== name)
          return new Response(null, { status: 204 })
        }
        return jsonResponse(list)
      }
      if (url.includes(`${API_ROOT}/aliases`)) {
        if (method === "DELETE") {
          aliasList = []
          return new Response(null, { status: 204 })
        }
        return jsonResponse(aliasList)
      }
      if (url.includes(`${API_ROOT}/tool-settings`)) {
        return jsonResponse({
          fields: [
            {
              key: "guardrails_url",
              service: "guardrails",
              type: "url",
              value: guardrailsUrl,
            },
          ],
        })
      }
      if (url.includes(`${API_ROOT}/catalog/models`)) {
        const term = (
          new URL(url, "http://localhost").searchParams.get("search") ?? ""
        )
          .trim()
          .toLowerCase()
        return jsonResponse(
          catalogResponse(
            (opts.catalog ?? []).filter(
              (model) =>
                !term ||
                [model.name, model.id, ...model.selectors].some((value) =>
                  value.toLowerCase().includes(term),
                ),
            ),
          ),
        )
      }
      // Both key surfaces answer the same shape, so one branch covers the
      // operator's `/keys` and a member's `/organizations/me/keys`.
      if (
        url.includes(`${API_ROOT}/keys`) ||
        url.includes(`${API_ROOT}/organizations/me/keys`)
      ) {
        return jsonResponse(opts.keys ?? [])
      }
      if (url.includes(`${API_ROOT}/users`)) return jsonResponse(USERS)
      if (url.includes(`${API_ROOT}/models`))
        return jsonResponse({ object: "list", data: [] })
      return jsonResponse([])
    })
  return { spy, calls }
}

// The user picker asks the organization roster what to call each owner, and that
// read is gated on the `organizations` surface, so these pages need the
// deployment context the shell always gives them.
export function renderPage(
  ui: ReactElement,
  url = "/",
  routes: TestRouterOptions["routes"] = [],
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    </DeploymentProvider>,
    { wrapper: withRouter({ url, routes }) },
  )
}

// The workspace a tenant admin's write is scoped to comes from the shell's
// switcher, so the provider is part of the harness for those tests. Outside it
// `useSelectedWorkspace` answers "none selected", which is the state that
// leaves an admin with the read-only page.
export const ADMIN_WORKSPACE = "44444444-4444-4444-4444-444444444444"

export function renderInWorkspace(
  ui: ReactElement,
  url = "/",
  routes: TestRouterOptions["routes"] = [],
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>
        <SelectedWorkspaceProvider>{ui}</SelectedWorkspaceProvider>
      </QueryClientProvider>
    </DeploymentProvider>,
    { wrapper: withRouter({ url, routes }) },
  )
}

export function adminContext(): OrganizationContext {
  return organizationContext({
    deployment_operator: false,
    role: "admin",
    workspace_memberships: [
      { workspace_id: ADMIN_WORKSPACE, name: "Alpha one", role: "admin" },
    ],
  })
}

/** The bodies of the deployment-wide policy writes, in the order they were sent.
 *
 *  Matched on the exact path, not a prefix: `/routing/policies/explain` is a
 *  POST too, and counting one of those as a write would put a phantom row in
 *  every assertion about how many writes a submit made.
 */
export function policyWrites(
  calls: { url: string; method: string; body: unknown }[],
): { name: string; spec: PolicySpec; user_id?: string | null }[] {
  return calls
    .filter(
      (call) =>
        call.method === "POST" &&
        call.url.endsWith(`${API_ROOT}/routing/policies`),
    )
    .map(
      (call) =>
        call.body as {
          name: string
          spec: PolicySpec
          user_id?: string | null
        },
    )
}
