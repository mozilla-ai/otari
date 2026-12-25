import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render } from "@testing-library/react"
import type { ReactElement } from "react"
import { vi } from "vitest"

import type {
  DeploymentBootstrap,
  InFlightResponse,
  OrganizationMember,
  ScopedBudget,
  TraceDetail,
  TraceSummary,
  UsageEntry,
} from "@/client"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap } from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

export function entry(overrides: Partial<UsageEntry> = {}): UsageEntry {
  const row = {
    id: "req-1",
    user_id: "alice",
    api_key_id: "key-1",
    timestamp: new Date().toISOString(),
    model: "gpt-4o",
    provider: "openai",
    endpoint: "/v1/chat/completions",
    prompt_tokens: 1200,
    completion_tokens: 300,
    total_tokens: 1500,
    cache_read_tokens: null,
    cache_write_tokens: null,
    cache_write_1h_tokens: null,
    billing_meters: null,
    pricing_breakdown: null,
    cost: 0.0123,
    status: "success",
    error_message: null,
    status_code: null,
    latency_ms: 842,
    provider_latency_ms: null,
    ttft_ms: null,
    output_tokens_per_second: null,
    source: "gateway",
    source_label: null,
    counts_toward_budget: true,
    deployment_paid: false,
    ...overrides,
  }
  return {
    ...row,
    // Mirror the server's derivation unless a test explicitly overrides it.
    bulk_editable:
      overrides.bulk_editable ??
      (!row.counts_toward_budget && row.source !== "gateway"),
  }
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

// Usage hooks wait for organization context before choosing their route scope.
export function operatorContext(): Response {
  return jsonResponse({
    organization_member_id: "om-1",
    role: "owner",
    status: "active",
    organization: {
      id: "org-1",
      name: "Acme",
      slug: "acme",
      created_by_user_id: null,
      created_at: new Date().toISOString(),
      updated_at: null,
    },
    deployment_operator: true,
    provider_key_encryption_available: true,
    workspace_memberships: [],
  })
}

interface FetchCall {
  url: string
  method: string
  body: string | undefined
}

export function mockApi(
  opts: {
    rows?: UsageEntry[]
    // Thunks let polling tests change the response after rendering.
    total?: number | (() => number)
    groupRows?: UsageEntry[]
    users?: string[]
    inFlight?: InFlightResponse | (() => InFlightResponse)
    workspace?: string
    deploymentOperator?: boolean
    // The caller's organization role; the default is the owner the operator is.
    role?: string
    members?: OrganizationMember[]
    // The signed-in person's identity id, which the context's `caller` carries.
    callerId?: string
    // The trace explorer's reads: one page of sessions, and the one that opens.
    traces?: TraceSummary[]
    traceDetail?: TraceDetail
    // The session a request was traced into; without one, the lookup is a 404.
    requestTrace?: TraceSummary
    // The deployment's spend ceilings, which the session panel reads per key.
    ceilings?: ScopedBudget[]
  } = {},
) {
  const rows = opts.rows ?? []
  const total = () => {
    const t = opts.total ?? rows.length
    return typeof t === "function" ? t() : t
  }
  const inFlight = () => {
    const f = opts.inFlight ?? { requests: [], total: 0 }
    return typeof f === "function" ? f() : f
  }
  const calls: FetchCall[] = []

  const mock = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()
      calls.push({
        url,
        method,
        body: typeof init?.body === "string" ? init.body : undefined,
      })

      if (url.endsWith(`${API_ROOT}/usage`) && method === "DELETE") {
        return jsonResponse({ deleted: 1 })
      }
      if (url.includes(`${API_ROOT}/usage/set-price`)) {
        return jsonResponse({ matched: 1, updated: 1, unchanged: 0 })
      }
      // Reads serve both deployment and organization scopes; writes stay global.
      if (url.includes("/usage/count")) {
        return jsonResponse({ total: total() })
      }
      if (url.includes("/usage/in-flight")) {
        return jsonResponse(inFlight())
      }
      if (url.includes("/usage/summary")) {
        const models = Array.from(new Set(rows.map((r) => r.model)))
        return jsonResponse({
          start_date: "",
          end_date: "",
          bucket: "day",
          totals: {
            cost: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            request_count: 0,
            error_count: 0,
            avg_latency_ms: null,
          },
          by_model: models.map((m) => ({
            key: m,
            cost: 0,
            tokens: 0,
            requests: 0,
            is_other: false,
          })),
          // Label-free breakdowns keep picker options and chip labels as bare IDs.
          by_user: (opts.users ?? ["alice", "bob"]).map((u) => ({
            key: u,
            cost: 0,
            tokens: 0,
            requests: 0,
            is_other: false,
          })),
          by_api_key: [],
          by_provider: Array.from(new Set(rows.map((r) => r.provider))).map(
            (p) => ({
              key: p,
              cost: 0,
              tokens: 0,
              requests: 0,
              is_other: false,
            }),
          ),
          by_source: Array.from(new Set(rows.map((r) => r.source))).map(
            (s) => ({
              key: s,
              cost: 0,
              tokens: 0,
              requests: 0,
              is_other: false,
            }),
          ),
          series: [],
        })
      }
      // The catalog the Overview's setup guide gates on: one model, so a page
      // under test has something to route to.
      if (url.endsWith(`${API_ROOT}/models`)) {
        return jsonResponse({
          object: "list",
          data: [{ id: "m", object: "model", created: 0, owned_by: "openai" }],
        })
      }
      if (url.includes("/traces/count")) {
        return jsonResponse({ count: (opts.traces ?? []).length })
      }
      if (url.includes("/traces/series")) {
        return jsonResponse({ bucket: "hour", points: [] })
      }
      if (url.includes("/traces/requests/")) {
        return opts.requestTrace
          ? jsonResponse(opts.requestTrace)
          : jsonResponse({ detail: "No trace holds the request" }, 404)
      }
      if (url.includes("/traces/audit/break-glass")) {
        return jsonResponse({ items: [], has_more: false })
      }
      if (/\/traces\/[^?]+/.test(url)) {
        return opts.traceDetail
          ? jsonResponse(opts.traceDetail)
          : new Response(JSON.stringify({ detail: "Trace not found" }), {
              status: 404,
            })
      }
      if (url.includes("/traces")) {
        return jsonResponse({ items: opts.traces ?? [], has_more: false })
      }
      if (url.includes("/usage")) {
        // Group lookups can return siblings absent from the page's own rows.
        const asked = new URL(url, "http://localhost").searchParams.getAll(
          "request_group_id",
        )
        if (asked.length) {
          const pool = opts.groupRows ?? rows
          return jsonResponse(
            pool.filter(
              (r) => r.request_group_id && asked.includes(r.request_group_id),
            ),
          )
        }
        return jsonResponse(rows)
      }
      if (url.includes(`${API_ROOT}/scoped-budgets`)) {
        const query = new URL(url, "http://localhost").searchParams
        return jsonResponse(
          (opts.ceilings ?? []).filter(
            (ceiling) =>
              (!query.has("scope_type") ||
                ceiling.scope_type === query.get("scope_type")) &&
              (!query.has("scope_id") ||
                ceiling.scope_id === query.get("scope_id")),
          ),
        )
      }
      if (url.includes(`${API_ROOT}/organizations/me/members`)) {
        const members = opts.members ?? []
        const asked = new URL(url, "http://localhost").searchParams
        const limit = Number(asked.get("limit") ?? members.length)
        const skip = Number(asked.get("skip") ?? 0)
        return jsonResponse({
          data: members.slice(skip, skip + limit),
          count: members.length,
          total: members.length,
        })
      }
      if (url.endsWith(`${API_ROOT}/organizations/me`)) {
        return jsonResponse({
          organization_member_id: "om-1",
          role: opts.role ?? "owner",
          status: "active",
          organization: {
            id: "org-1",
            name: "Acme",
            slug: "acme",
            created_by_user_id: null,
            created_at: new Date().toISOString(),
            updated_at: null,
          },
          ...(opts.callerId ? { caller: { user_id: opts.callerId } } : {}),
          deployment_operator: opts.deploymentOperator ?? true,
          provider_key_encryption_available: true,
          workspaces: opts.workspace
            ? [
                {
                  workspace_id: opts.workspace,
                  name: "Production",
                  role: "owner",
                  inherited: false,
                },
              ]
            : [],
        })
      }
      return jsonResponse([])
    })

  return { mock, calls }
}

export function renderPage(
  ui: ReactElement,
  route = "/activity",
  deployment: Partial<DeploymentBootstrap> = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap(deployment)}>
      <QueryClientProvider client={client}>
        <SelectedWorkspaceProvider>{ui}</SelectedWorkspaceProvider>
      </QueryClientProvider>
    </DeploymentProvider>,
    {
      wrapper: withRouter({ url: route }),
    },
  )
}

// Exclude supporting reads and mutations from pagination/filter assertions.
export function listCalls(calls: FetchCall[]): string[] {
  return calls
    .filter(
      (c) =>
        c.method === "GET" &&
        c.url.includes(`${API_ROOT}/usage`) &&
        !c.url.includes("/count") &&
        !c.url.includes("/summary") &&
        !c.url.includes("/in-flight") &&
        !c.url.includes("/set-price"),
    )
    .map((c) => c.url)
}

/**
 * The page has mounted and asked for its rows. The first mount in a file can
 * outlast `findBy`'s one second on a loaded runner, so a test waits it out here.
 */
export async function listRequested(
  calls: FetchCall[],
  asked: (calls: FetchCall[]) => unknown[] = listCalls,
) {
  const giveUp = Date.now() + 4_500
  while (asked(calls).length === 0) {
    if (Date.now() > giveUp)
      throw new Error("The page never sent its first request")
    await act(() => new Promise((resolve) => setTimeout(resolve)))
  }
}

export function countCalls(calls: FetchCall[]): string[] {
  return calls
    .filter(
      (c) => c.method === "GET" && c.url.includes(`${API_ROOT}/usage/count`),
    )
    .map((c) => c.url)
}
