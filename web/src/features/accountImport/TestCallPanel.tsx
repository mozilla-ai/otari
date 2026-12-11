import { Spinner } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import { useEffect, useRef } from "react"
import { FiAlertCircle, FiCheck } from "react-icons/fi"
import type { CreatedImportedKey } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import {
  type TestCallOutcome,
  useImportTestCall,
} from "@/shared/api/accountImport"
import { providerDisplayName } from "@/shared/helpers/providers"
import { INLINE_LINK } from "./importFace"
import { formatMoney, maskedTail, priceEditorSearch } from "./planFormat"

/** Where an OpenRouter account adds credit. */
const OPENROUTER_CREDITS_URL = "https://openrouter.ai/settings/credits"

/** A provider id or name that is OpenRouter's, which the import connects for requests. */
function isOpenRouterProvider(provider: string): boolean {
  return provider.trim().toLowerCase().startsWith("openrouter")
}

/** The route a passed call took, in words: `through OpenRouter`, `served by OpenAI`. */
function routeLabel(provider: string): string {
  if (provider === "") return ""
  return isOpenRouterProvider(provider)
    ? "through OpenRouter"
    : `served by ${providerDisplayName(provider)}`
}

/**
 * The gateway's wording for a provider account out of credit, a contract
 * value: an upstream payment refusal reaches the caller as a 502 carrying
 * exactly this, with no code and no provider header.
 */
export const UPSTREAM_BILLING_MESSAGE =
  "The upstream provider account is out of credit or over its billing limit. Top up the provider account, or route this model to a provider that has credit."

/** What the server knows about where the test call goes. */
export interface ExpectedRoute {
  /** The provider the call is expected to take, by id, or `""`. */
  provider: string
  /** The only route the model has, so a provider refusal came from it. */
  isOnlyRoute: boolean
}

type FailureKind =
  | "unreachable"
  | "rate_limited"
  | "pricing_required"
  | "insufficient_funds"
  | "gateway"
  | "openrouter_credit"
  | "provider_credit"
  | "other"

/**
 * Who refused the call, Otari's own refusals first: a code the gateway sent
 * is its own, whatever provider the call was headed for. A provider out of
 * credit is named only when it was the model's only route; otherwise which
 * provider refused is a guess, and the copy says so.
 */
function classifyFailure(
  outcome: TestCallOutcome,
  expected: ExpectedRoute,
): FailureKind {
  if (outcome.status === 0) return "unreachable"
  // A provider's 429, relayed (coded) or passed through (uncoded). The
  // gateway's own `rate_limited` is Otari's refusal, said as one below.
  if (
    outcome.status === 429 &&
    (outcome.gatewayCode === "" ||
      outcome.gatewayCode === "upstream_rate_limited")
  )
    return "rate_limited"
  if (outcome.gatewayCode === "pricing_required") return "pricing_required"
  if (outcome.gatewayCode === "insufficient_funds") return "insufficient_funds"
  if (outcome.status === 502 && outcome.message === UPSTREAM_BILLING_MESSAGE) {
    return expected.isOnlyRoute && isOpenRouterProvider(expected.provider)
      ? "openrouter_credit"
      : "provider_credit"
  }
  if (outcome.gatewayCode !== "") return "gateway"
  return "other"
}

/** The failure in one sentence, blaming whoever refused it. No status code. */
function failureHeadline(
  kind: FailureKind,
  outcome: TestCallOutcome,
  openRouterKey: string | undefined,
  expected: ExpectedRoute,
): string {
  const detail = outcome.message ? `: ${outcome.message}` : "."
  switch (kind) {
    case "unreachable":
      return "Couldn't reach the gateway."
    case "rate_limited": {
      // The provider the gateway named, or the one route there was.
      const provider =
        outcome.provider || (expected.isOnlyRoute ? expected.provider : "")
      // With the provider's reason, which may name a quota waiting won't fix.
      if (provider === "")
        return `The provider is rate-limiting requests${detail}`
      return `${isOpenRouterProvider(provider) ? "OpenRouter" : providerDisplayName(provider)} is rate-limiting requests${detail}`
    }
    case "pricing_required":
      return "Otari refused the test call: the model has no price yet."
    case "insufficient_funds":
      return "Otari refused the test call: your organization has no funds for requests this deployment pays for."
    case "gateway":
      return `Otari refused the test call${detail}`
    case "openrouter_credit":
      return openRouterKey
        ? `OpenRouter refused the test call: key ${maskedTail(openRouterKey)} is out of credit.`
        : "OpenRouter refused the test call: the key is out of credit."
    case "provider_credit":
      return "A provider refused the test call: its account is out of credit or over its billing limit."
    case "other":
      return outcome.provider
        ? `${providerDisplayName(outcome.provider)} refused the test call${detail}`
        : `The test call failed${detail}`
  }
}

function TopUpLink() {
  return (
    <DocsLink href={OPENROUTER_CREDITS_URL} className="max-md:min-h-11">
      Top up at OpenRouter
    </DocsLink>
  )
}

function ProviderKeysLink() {
  return (
    <Link to="/organization/provider-keys" className={INLINE_LINK}>
      Add a provider key
    </Link>
  )
}

/**
 * What to do about a refusal, in plain words, where the code says which. Inline,
 * after the headline, so the failed call stays a short block in the status band.
 */
function FailureHelp({
  kind,
  outcome,
  model,
  expected,
}: {
  kind: FailureKind
  outcome: TestCallOutcome
  model: string
  expected: ExpectedRoute
}) {
  switch (kind) {
    case "pricing_required":
      return (
        <Link
          to="/organization/provider-keys"
          search={priceEditorSearch(model)}
          className={INLINE_LINK}
        >
          {`Set a price for ${model}`}
        </Link>
      )
    case "insufficient_funds":
      return outcome.billingUrl ? (
        <a href={outcome.billingUrl} className={INLINE_LINK}>
          Add funds
        </a>
      ) : (
        "Add funds, then test again."
      )
    case "gateway":
      return "Fix what it says, then test again."
    case "unreachable":
      return "Check your connection, then test again."
    case "rate_limited":
      return outcome.message
        ? "Do what it says, or test again in a minute."
        : "Test again in a minute."
    case "openrouter_credit":
      return (
        <span className="inline-flex flex-wrap gap-x-4">
          <TopUpLink />
          <ProviderKeysLink />
        </span>
      )
    case "provider_credit":
      return isOpenRouterProvider(expected.provider) ? (
        <>
          {
            "It was expected to go through OpenRouter, so check that credit first. "
          }
          <TopUpLink />
        </>
      ) : (
        <>
          {"Top up that provider, or use another with credit. "}
          <ProviderKeysLink />
        </>
      )
    default:
      return (
        <>
          {"Fix what it says, then test again. "}
          <ProviderKeysLink />
        </>
      )
  }
}

/** What the test call goes through: a key this import created, or an earlier one's route. */
export type TestCallKey =
  | { kind: "created"; key: CreatedImportedKey }
  /**
   * A key an earlier import created, whose secret Otari no longer holds: the
   * call goes through the session in its workspace, which takes the same
   * route, and the page never says it was sent with that key.
   */
  | { kind: "existing"; name: string; workspaceId: string }

/**
 * One real completion through the new keys' route, sent on its own as soon as
 * the keys exist, so "it works" is something the dialog has seen rather than
 * promised. Compact, because it lives in the dialog's status band. The model
 * it names is the one it sent, whatever id the provider answers with.
 */
export function TestCallPanel({
  testKey,
  model,
  openRouterKey,
  expected = { provider: "", isOnlyRoute: false },
  onPassed,
}: {
  /** What the call goes through; the caller renders no panel without one. */
  testKey: TestCallKey
  /** The model id to send; never `""`. */
  model: string
  /**
   * The OpenRouter key requests can go through, as its label (`""` when the
   * label is unknown), or absent when there is no such route: what a payment
   * refusal is blamed on, and what a passed call is billed to.
   */
  openRouterKey?: string
  /** Where the server expects the call to go, and whether nowhere else could. */
  expected?: ExpectedRoute
  onPassed: (model: string) => void
}) {
  const call = useImportTestCall()
  const run = () => {
    call.mutate(
      {
        via:
          testKey.kind === "created"
            ? { secret: testKey.key.secret }
            : { workspaceId: testKey.workspaceId },
        model,
      },
      {
        onSuccess: (outcome) => {
          if (outcome.isOk) onPassed(model)
        },
      },
    )
  }
  // Once, on arrival. The ref keeps a re-mounted effect from sending a second call.
  const hasStarted = useRef(false)
  // biome-ignore lint/correctness/useExhaustiveDependencies: runs once when the panel appears
  useEffect(() => {
    if (hasStarted.current) return
    hasStarted.current = true
    run()
  }, [])

  const keyName = testKey.kind === "created" ? testKey.key.name : testKey.name
  const through =
    testKey.kind === "created"
      ? `key ${keyName}`
      : `the route key ${keyName} uses`
  if (call.isPending || call.isIdle) {
    return (
      <p role="status" className="flex items-center gap-2 text-body">
        <Spinner size="sm" aria-hidden="true" />
        {`Sending a test call through ${through}…`}
      </p>
    )
  }
  const outcome = call.data
  if (outcome?.isOk) {
    // A served call names its provider; the expected one stands in only
    // where it was the one route there was.
    const provider =
      outcome.provider || (expected.isOnlyRoute ? expected.provider : "")
    const route = routeLabel(provider)
    const paysOpenRouter =
      isOpenRouterProvider(provider) ||
      (provider === "" && openRouterKey !== undefined)
    const details = [
      model,
      route,
      `${outcome.latencyMs} ms`,
      // Billed to OpenRouter credit, said once: the route says it where known.
      outcome.costUsd
        ? `${formatMoney(outcome.costUsd)}${paysOpenRouter && route === "" ? " billed to your OpenRouter credit" : ""}`
        : "",
    ].filter((part) => part !== "")
    return (
      <div role="status" className="flex min-w-0 flex-col gap-0.5">
        <p className="flex items-center gap-2 text-emphasis text-success">
          <FiCheck aria-hidden className="size-4 shrink-0" />
          Test call passed
        </p>
        <p className="text-mono-caption break-words text-muted">
          {details.join(" · ")}
        </p>
      </div>
    )
  }
  const kind = outcome ? classifyFailure(outcome, expected) : "other"
  // A refused call is an answer rather than an exception, so its words come
  // from here: who refused it, and what to do about it. No status code.
  return (
    <div
      role="alert"
      className="flex w-full min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-2"
    >
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <p className="flex items-center gap-2 text-emphasis text-danger">
          <FiAlertCircle aria-hidden className="size-4 shrink-0" />
          Test call failed
        </p>
        {outcome ? (
          <p className="text-caption">
            <span>
              {failureHeadline(kind, outcome, openRouterKey, expected)}
            </span>{" "}
            <span>
              <FailureHelp
                kind={kind}
                outcome={outcome}
                model={model}
                expected={expected}
              />
            </span>
          </p>
        ) : null}
      </div>
      <Button className="min-h-11 shrink-0 md:min-h-8" size="sm" onPress={run}>
        Test again
      </Button>
    </div>
  )
}
