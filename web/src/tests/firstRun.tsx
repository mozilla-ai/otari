import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { vi } from "vitest"

import type {
  OrganizationContext,
  PlatformConnectStatus,
  WorkspaceActivation,
} from "@/client"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  workspaceActivation,
} from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

export const WORKSPACE = "44444444-4444-4444-4444-444444444444"

export interface GatewayOptions {
  /** "member" for someone an admin added: no management of the workspace. */
  role?: "owner" | "member" | "viewer"
  operator?: boolean
  /** The caller opens the workspace by organization role, not as a member. */
  isInherited?: boolean
  /** The server predates `workspaces` and sends only the memberships. */
  sendsOnlyMemberships?: boolean
  canStoreKey?: boolean
  workspaceName?: string
  activation?: WorkspaceActivation
  /** The model ids the caller may call. */
  models?: string[]
  /** Providers the deployment already serves, configured and hosted. */
  configured?: string[]
  hosted?: string[]
  /** Served requests already in the workspace, as the usage count reads them. */
  requests?: number
  /** Served requests in the organization's other workspaces, which only its own count reads. */
  otherRequests?: number
  settings?: { require_pricing: boolean; default_pricing: boolean }
  /** Each connect status read takes the next, the last one repeating. */
  connectStatuses?: PlatformConnectStatus[]
  /** What connecting stored, as the hosted model list. */
  connectedModels?: { model: string; vendor: string; enabled?: boolean }[]
  /** Makes the workspace rename answer this status. */
  renameStatus?: number
  /** Makes starting a connection answer this status (otari.ai unreachable is 502). */
  connectStartStatus?: number
  /** A provider whose catalog entry needs no API key (a local one). */
  requiresApiKey?: boolean
  /** Makes reading the settings answer this status. */
  settingsStatus?: number
  /** Makes the organization's usage count answer this status. */
  usageCountStatus?: number
  /** Makes creating a hosted provider answer this status. */
  createProviderStatus?: number
  /** Makes switching a minted key to accept any user answer this status. */
  keySwitchStatus?: number
  /** Registers the otari CLI as an OAuth app, which is what offers `otari setup`. */
  cliSetup?: boolean
  /** Leaves the question of whether the otari CLI is registered unanswered. */
  cliSetupPending?: boolean
  /** Every workspace the caller belongs to; the first is the selected one. */
  workspaces?: { id: string; name: string }[]
  /** The deployment's `max_api_key_lifetime_days`, which the minted key then expires at. */
  keyLifetimeDays?: number
  /** The expiry the guide's key comes back with, as a rotated key keeps its own; by default the limit from now. */
  keyExpiresAt?: string
  /** Each read of the connected model list takes the next, the last one repeating. */
  connectedModelsStatuses?: number[]
  /** The caller's own API keys, as a later visit finds them. */
  ownKeys?: object[]
}

/**
 * The transport for the first run, answering each read it makes and recording
 * each call as `METHOD path`. State a flow moves (the activation, the provider
 * list, the settings) is held here, so a refetch after a write sees the write.
 */
export function mockGateway(options: GatewayOptions = {}) {
  const {
    role = "owner",
    operator = true,
    canStoreKey = true,
    activation = workspaceActivation(),
    models = ["openai/gpt-4o-mini"],
    requests = 0,
    otherRequests = 0,
    usageCountStatus = 200,
    connectedModels = [],
    renameStatus = 200,
    connectStartStatus = 200,
    requiresApiKey = true,
    settingsStatus = 200,
    createProviderStatus = 200,
    keySwitchStatus = 200,
  } = options
  let workspaceName = options.workspaceName ?? "Default workspace"
  let current = activation
  const hosted = [...(options.hosted ?? [])]
  let settings = options.settings ?? {
    require_pricing: true,
    default_pricing: false,
  }
  let served = models
  const statuses = [...(options.connectStatuses ?? [{ status: "idle" }])]
  const calls: string[] = []
  const bodies: Record<string, unknown> = {}

  const mock = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input, init) => {
      const url = String(input)
      const method = (init?.method ?? "GET").toUpperCase()
      const path = url.slice(url.indexOf(API_ROOT) + API_ROOT.length)
      const route = path.split("?")[0] as string
      calls.push(`${method} ${route}`)
      if (init?.body)
        bodies[`${method} ${route}`] = JSON.parse(String(init.body))

      if (route === "/oauth/apps/clients") {
        if (options.cliSetupPending) return new Promise<Response>(() => {})
        return options.cliSetup
          ? Response.json({ client_id: "otari-cli", name: "Otari CLI" })
          : Response.json({ detail: "Not found" }, { status: 404 })
      }

      if (route === "/organizations/me") {
        return Response.json(
          organizationContext({
            role,
            deployment_operator: operator,
            provider_key_encryption_available: canStoreKey,
            max_api_key_lifetime_days: options.keyLifetimeDays ?? null,
            workspace_memberships: options.workspaces
              ? options.workspaces.map((workspace) => ({
                  workspace_id: workspace.id,
                  name: workspace.name,
                  role,
                }))
              : options.isInherited
                ? []
                : [{ workspace_id: WORKSPACE, name: workspaceName, role }],
            ...(options.sendsOnlyMemberships && { workspaces: undefined }),
            ...(options.isInherited && {
              workspaces: [
                {
                  workspace_id: WORKSPACE,
                  name: workspaceName,
                  role: "admin",
                  inherited: true,
                },
              ],
            }),
          }) satisfies OrganizationContext,
        )
      }
      if (route === "/workspaces" && method === "GET") {
        const rows = options.workspaces ?? [
          { id: WORKSPACE, name: workspaceName },
        ]
        return Response.json({ data: rows, count: rows.length })
      }
      if (route === "/providers") {
        return Response.json({
          providers: (options.configured ?? []).map((instance) => ({
            instance,
          })),
        })
      }
      if (route === "/providers/catalog") {
        return Response.json([{ id: "openai", name: "OpenAI" }])
      }
      if (route.startsWith("/providers/catalog/")) {
        return Response.json({ id: "openai", requires_api_key: requiresApiKey })
      }
      if (route === "/hosted-providers" && method === "POST") {
        if (createProviderStatus !== 200) {
          return Response.json(
            { detail: "Refused" },
            { status: createProviderStatus },
          )
        }
        hosted.push("openai")
        served = ["openai/gpt-4o-mini"]
        return Response.json({ name: "openai" })
      }
      if (route === "/hosted-providers") {
        return Response.json({ data: hosted.map((name) => ({ name })) })
      }
      if (route === "/hosted-providers/otari-ai/models") {
        const statuses = options.connectedModelsStatuses
        const answer =
          statuses && statuses.length > 1 ? statuses.shift() : statuses?.[0]
        if (answer !== undefined && answer !== 200) {
          return Response.json({ detail: "Down" }, { status: answer })
        }
        return Response.json({
          count: connectedModels.length,
          data: connectedModels.map((model) => ({
            id: model.model,
            model: model.model,
            vendor: model.vendor,
            enabled: model.enabled ?? true,
            provider: "otari-ai",
          })),
        })
      }
      if (route === "/settings") {
        if (method === "GET" && settingsStatus !== 200) {
          return Response.json({ detail: "Down" }, { status: settingsStatus })
        }
        if (method === "PATCH") {
          settings = { ...settings, ...JSON.parse(String(init?.body)) }
        }
        return Response.json(settings)
      }
      if (route === "/platform/connect") {
        if (method === "POST" && connectStartStatus !== 200) {
          return Response.json(
            { detail: "otari.ai could not be reached" },
            { status: connectStartStatus },
          )
        }
        if (method === "POST") {
          return Response.json({
            user_code: "BCDF-GHJK",
            verification_uri_complete: "https://otari.test/connect?code=BCDF",
            expires_in: 900,
          })
        }
        if (method === "DELETE") return new Response(null, { status: 204 })
        return Response.json(
          statuses.length > 1 ? statuses.shift() : statuses[0],
        )
      }
      if (route === `/workspaces/${WORKSPACE}` && method === "PATCH") {
        if (renameStatus !== 200) {
          return Response.json(
            { detail: "Name taken" },
            { status: renameStatus },
          )
        }
        workspaceName = JSON.parse(String(init?.body)).name
        return Response.json({ id: WORKSPACE, name: workspaceName })
      }
      if (route.endsWith("/activation/key")) {
        return Response.json({
          key: "gw-first-run-key",
          key_id: "88888888-8888-8888-8888-888888888888",
          key_prefix: "gw-first-r",
          key_suffix: "-key",
          key_name: "Setup guide",
          expires_at:
            options.keyExpiresAt ??
            (options.keyLifetimeDays
              ? new Date(
                  Date.now() + options.keyLifetimeDays * 86_400_000,
                ).toISOString()
              : null),
        })
      }
      if (route.endsWith("/activation/dismiss")) {
        current = workspaceActivation({
          experience_eligible: false,
          dismissed: true,
        })
        return Response.json({ message: "dismissed" })
      }
      if (route.endsWith("/activation")) return Response.json(current)
      if (route === "/models") {
        return Response.json({
          object: "list",
          data: served.map((id) => ({
            id,
            object: "model",
            created: 0,
            owned_by: "openai",
            deployment_managed: false,
            pricing_source: "none",
          })),
        })
      }
      if (route.startsWith("/organizations/me/keys/") && method === "PATCH") {
        return Response.json(
          keySwitchStatus === 200 ? {} : { detail: "Down" },
          { status: keySwitchStatus },
        )
      }
      if (route === "/organizations/me/keys") {
        return Response.json(options.ownKeys ?? [])
      }
      if (route === "/organizations/me/usage/count") {
        // The Playground's count is asked beside the total, and is none here.
        if (usageCountStatus !== 200) {
          return Response.json({ detail: "Down" }, { status: usageCountStatus })
        }
        if (url.includes("endpoint=")) return Response.json({ total: 0 })
        return Response.json({
          total: url.includes("workspace_id=")
            ? requests
            : requests + otherRequests,
        })
      }
      return Response.json({})
    })

  return Object.assign(mock, {
    calls,
    bodies,
    /** A provider added somewhere else, the way Hosted providers would. */
    addProvider() {
      hosted.push("openai")
      served = ["openai/gpt-4o-mini"]
    },
    /** Moves the state a flow is polling for, the way a real request would. */
    setActivation(next: WorkspaceActivation) {
      current = next
    },
  })
}

/** Makes a window the width of a phone, or not, for the media queries the flow reads. */
export function setNarrowWindow(isNarrow: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: isNarrow ? query.includes("max-width") : query.includes("pointer"),
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as typeof window.matchMedia
}

export async function renderWithGateway(
  ui: React.ReactNode,
  {
    platformConnect = true,
    url = "/",
    routes = [{ path: "/sessions", element: <p>SESSIONS</p> }],
  }: {
    platformConnect?: boolean
    url?: string
    routes?: { path: string; element: React.ReactNode }[]
  } = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const rendered = await renderWithRouter(
    <QueryClientProvider client={client}>
      <DeploymentProvider
        value={bootstrap({ platform_connect: platformConnect })}
      >
        <SelectedWorkspaceProvider>{ui}</SelectedWorkspaceProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
    { url, routes },
  )
  return Object.assign(rendered, { queryClient: client })
}
