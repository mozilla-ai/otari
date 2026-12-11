// Import from OpenRouter: every server call the import dialog makes.
//
// All three management calls are mutations rather than queries, the plan
// included: each carries a credential the operator pasted, and a credential
// never goes into a query key, a URL, browser storage or a log. The plan also
// has a side effect (the gateway stores it for apply), so caching it under a
// key would be wrong twice over. Plan and apply carry `longRequestSignal`: the
// server's own reads at OpenRouter and its provider-key tests can outrun the
// 30s default, and an apply the browser gave up on still mints keys whose
// one-time secrets nobody would then see.
//
// The test call is the one request here that is not a management request. It
// authenticates with a key the import just created rather than with the
// session, so it goes out on its own `fetch` with no cookie, which is also what
// keeps a refusal there from signing the operator out. When the import created
// no key and the test proves an earlier one's route instead, whose secret Otari
// no longer holds, it goes through the Playground's session completion in that
// key's workspace: the same pipeline and the same workspace routing.

import { useMutation, useQueryClient } from "@tanstack/react-query"
import type {
  ImportPlan,
  ImportResult,
  OpenRouterApplyRequest,
  OpenRouterKeyCheck,
  OpenRouterKeyCheckRequest,
  OpenRouterPlanRequest,
} from "@/client"
import { API_ROOT, apiFetch, longRequestSignal } from "@/shared/api/client"
import { invalidateOrgProviderKeys } from "@/shared/api/organizations"
import { requestPolicy } from "@/shared/api/overlayRequestPolicy"
import {
  KEYS,
  ORGANIZATION_BUDGETS,
  ORGANIZATION_SPEND_CEILINGS,
} from "@/shared/api/queryKeys"

const ROOT = "/organizations/me/imports/openrouter"

export function usePlanOpenRouterImport() {
  return useMutation({
    mutationFn: (body: OpenRouterPlanRequest) =>
      apiFetch<ImportPlan>(`${ROOT}/plan`, {
        method: "POST",
        body: JSON.stringify(body),
        signal: longRequestSignal(),
      }),
    // The variables hold the pasted key, so nothing about this call outlives it.
    gcTime: 0,
  })
}

export function useCheckOpenRouterKey() {
  return useMutation({
    mutationFn: (body: OpenRouterKeyCheckRequest) =>
      apiFetch<OpenRouterKeyCheck>(`${ROOT}/key-check`, {
        method: "POST",
        body: JSON.stringify(body),
      }),
    gcTime: 0,
  })
}

export function useApplyOpenRouterImport() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OpenRouterApplyRequest) =>
      apiFetch<ImportResult>(`${ROOT}/apply`, {
        method: "POST",
        body: JSON.stringify(body),
        signal: longRequestSignal(),
      }),
    gcTime: 0,
    // An import creates keys, their budgets and ceilings, and provider keys,
    // the OpenRouter fallback among them, which offer their models.
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_BUDGETS] })
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_SPEND_CEILINGS],
      })
      invalidateOrgProviderKeys(queryClient, {
        offeredModels: true,
        catalog: true,
      })
    },
  })
}

/** What one test completion showed, success or not. */
export interface TestCallOutcome {
  isOk: boolean
  status: number
  /** The provider that served or refused it, as its id, or `""`. */
  provider: string
  latencyMs: number
  /** `usage.cost_usd` as the gateway wrote it, or `""` when unpriced. */
  costUsd: string
  /**
   * The code Otari itself refused with (`Otari-Error-Code`, or `code` in the
   * body), or `""`: a code inside an OpenAI error envelope may be a
   * provider's, which is not the gateway refusing.
   */
  gatewayCode: string
  /** The refusal's own message, or `""` on success. */
  message: string
  /**
   * Where an organization refused for insufficient funds adds them, or `""`.
   * Only an `https:` URL, since it becomes a link.
   */
  billingUrl: string
}

const TEST_CALL_PROMPT = "Reply with: ok"

/** Why a call answered 200 without a completion still failed. */
export const NO_COMPLETION_MESSAGE = "The answer held no completion."

/** The refusal shapes a completion can carry: the gateway's and OpenAI's. */
interface RefusalBody {
  detail?: unknown
  code?: unknown
  billing_url?: unknown
  error?: { message?: unknown }
}

function isHttps(url: string): boolean {
  try {
    return new URL(url).protocol === "https:"
  } catch {
    return false
  }
}

/** Covers the response body too, so a stalled gateway or proxy ends in a failed call the page can retry. */
const TEST_CALL_TIMEOUT_MS = 60_000

/** How a test call authenticates: a new key's secret, or the session in a workspace. */
type TestCallVia = { secret: string } | { workspaceId: string }

/**
 * Send one small completion with an imported key, and report what came back.
 *
 * Never throws on an HTTP refusal: a failed test call is an answer the page
 * shows, not an error. A network failure reads as status 0.
 */
async function sendTestCompletion({
  via,
  model,
}: {
  via: TestCallVia
  model: string
}): Promise<TestCallOutcome> {
  const signal = AbortSignal.timeout(TEST_CALL_TIMEOUT_MS)
  const started = performance.now()
  const policy = requestPolicy()
  const byKey = "secret" in via
  let response: Response
  try {
    response = await fetch(
      byKey
        ? `${policy.origin}${API_ROOT}/chat/completions`
        : `${policy.origin}${API_ROOT}/playground/chat/completions?workspace_id=${encodeURIComponent(via.workspaceId)}`,
      {
        method: "POST",
        // A key is the credential on its own, so the session cookie must not
        // ride along; without one the session is the credential.
        credentials: byKey ? "omit" : policy.credentials,
        headers: {
          ...(byKey ? { Authorization: `Bearer ${via.secret}` } : {}),
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({
          model,
          messages: [{ role: "user", content: TEST_CALL_PROMPT }],
          max_tokens: 8,
          stream: false,
        }),
        signal,
      },
    )
  } catch {
    return {
      isOk: false,
      status: 0,
      provider: "",
      latencyMs: Math.round(performance.now() - started),
      costUsd: "",
      gatewayCode: "",
      message: "Could not reach the gateway.",
      billingUrl: "",
    }
  }
  const latencyMs = Math.round(performance.now() - started)
  // A served call names its provider on `Otari-Provider`. A refusal names one
  // only when a provider made it, on `Otari-Error-Provider`, so a refusal of
  // Otari's own is never put in a provider's mouth.
  const provider =
    response.headers.get(
      response.ok ? "Otari-Provider" : "Otari-Error-Provider",
    ) ?? ""
  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    // Not JSON: the status is all there is to report.
  }
  if (response.ok) {
    const ok = (body ?? {}) as {
      choices?: unknown
      usage?: { cost_usd?: unknown }
    }
    // A 200 that is not a completion (a proxy's page, a cut-off body) proves
    // nothing reached a model, and no provider is to blame for it.
    if (!Array.isArray(ok.choices)) {
      return {
        isOk: false,
        status: response.status,
        provider: "",
        latencyMs,
        costUsd: "",
        gatewayCode: "",
        message: NO_COMPLETION_MESSAGE,
        billingUrl: "",
      }
    }
    return {
      isOk: true,
      status: response.status,
      provider,
      latencyMs,
      costUsd:
        typeof ok.usage?.cost_usd === "string" ||
        typeof ok.usage?.cost_usd === "number"
          ? String(ok.usage.cost_usd)
          : "",
      gatewayCode: "",
      message: "",
      billingUrl: "",
    }
  }
  const refusal = (body ?? {}) as RefusalBody
  const message =
    typeof refusal.error?.message === "string"
      ? refusal.error.message
      : typeof refusal.detail === "string"
        ? refusal.detail
        : response.statusText
  const gatewayCode =
    response.headers.get("Otari-Error-Code") ||
    (typeof refusal.code === "string" ? refusal.code : "")
  const billingUrl =
    response.headers.get("Otari-Billing-Url") ||
    (typeof refusal.billing_url === "string" ? refusal.billing_url : "")
  return {
    isOk: false,
    status: response.status,
    provider,
    latencyMs,
    costUsd: "",
    gatewayCode,
    message,
    billingUrl: isHttps(billingUrl) ? billingUrl : "",
  }
}

export function useImportTestCall() {
  return useMutation({
    mutationFn: (variables: { via: TestCallVia; model: string }) =>
      sendTestCompletion(variables),
    gcTime: 0,
  })
}
