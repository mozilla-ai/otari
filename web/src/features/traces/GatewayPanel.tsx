import { useState } from "react"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Collection } from "@/design-system/layout/Collection"
import { SpendMeter } from "@/design-system/metrics/SpendMeter"
import { useApiKeyCeiling } from "@/shared/api/budgets"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { useRequestGroups } from "@/shared/api/usage"
import { formatPct, formatUsd } from "@/shared/helpers/format"
import {
  agentContext,
  errorPrompt,
  eventPrompt,
  withUsage,
} from "./agentPrompt"
import { CopyForAgent } from "./CopyForAgent"
import { CostByTool } from "./CostByTool"
import { GatewayEventRow } from "./GatewayEventRow"
import type { GatewayEvent } from "./gateway"
import { SessionAtAGlance } from "./SessionAtAGlance"
import type { Trace } from "./types"
import { useRouteLink } from "./useRouteLink"

type Gateway = NonNullable<Trace["gateway"]>

function Spend({
  cost,
  apiKeyId,
  isAtApiPrices,
}: {
  cost: number
  apiKeyId: string
  isAtApiPrices: boolean
}) {
  // The ceilings read is deployment-wide, so only an operator asks for it.
  const { isOperator } = useDeploymentOperator()
  const ceiling = useApiKeyCeiling(apiKeyId, isOperator)
  const limit = ceiling.data?.max_budget ?? null
  // At a glance states the total; this says what it means for the key.
  const sentences = [
    isAtApiPrices
      ? "The cost above is at API prices: the agent reported its requests rather than sending them through Otari, so on a subscription plan it is what they are worth, not what was charged."
      : null,
    ceiling.data && limit !== null
      ? `This session is ${formatPct(limit > 0 ? cost / limit : 0)} of this key's ${formatUsd(limit)} ceiling, which has ${formatUsd(ceiling.data.current_spend)} spent this period.`
      : ceiling.isSuccess && !ceiling.data
        ? "This key has no spend ceiling of its own."
        : null,
  ].filter((sentence) => sentence !== null)
  // The ceiling's sentence is held as a line while it loads, so the section
  // does not appear only once the read lands.
  if (sentences.length === 0 && !ceiling.isLoading) return null
  return (
    <section className="flex flex-col gap-1.5">
      <h3 className="text-overline">Spend</h3>
      {sentences.length > 0 ? (
        <p className="text-body">{sentences.join(" ")}</p>
      ) : (
        <Skeleton className="h-5 w-3/4" />
      )}
      {ceiling.data && limit !== null ? (
        <SpendMeter
          spent={ceiling.data.current_spend}
          allocated={limit}
          ariaLabel="This key's spend against its ceiling"
          className="max-w-80"
        />
      ) : null}
    </section>
  )
}

// Past this many events a routing row shrinks to a sentence and a link, and the
// rates move to each request's own detail. A failure's copy is never cut.
const COMPACT_AFTER = 2
const SHOWN = 5

function SteppedIn({
  trace,
  events,
  onSelect,
}: {
  trace: Trace
  events: GatewayEvent[]
  onSelect: (spanId: string) => void
}) {
  const [isAllShown, setAllShown] = useState(false)
  const openBilling = useRouteLink("/organization/billing")
  const shown = isAllShown ? events : events.slice(0, SHOWN)
  const spans = new Map(trace.observations.map((span) => [span.id, span]))
  const rows = shown.map((event) => ({
    event,
    span: spans.get(event.failureSpanId ?? event.spanId),
  }))
  const groups = rows.flatMap(({ span }) =>
    span?.failure && span.requestGroupId ? [span.requestGroupId] : [],
  )
  const usage = useRequestGroups(groups)
  const entries = new Map(usage.data?.map((entry) => [entry.id, entry]))
  return (
    <section className="flex flex-col gap-1.5">
      <h3 className="text-overline">
        Where the gateway stepped in
        {events.length > 1 ? ` · ${events.length}` : ""}
      </h3>
      {events.length === 0 ? (
        <p className="text-caption text-subtle">
          Nothing in this session: no refusals, failures, fallbacks or guardrail
          flags.
        </p>
      ) : (
        <div className="@container">
          <Collection as="ul">
            {rows.map(({ event, span }) => {
              const entry = span && entries.get(span.id)
              const context = agentContext(trace, span, event)
              const prompt = span?.failure
                ? errorPrompt(
                    withUsage(span.failure, entry),
                    entry?.error_message ?? null,
                    { ...context, endpoint: entry?.endpoint },
                  )
                : eventPrompt(event, context)
              return (
                <li
                  key={`${event.spanId}-${event.word}`}
                  className="flex flex-col"
                >
                  <GatewayEventRow
                    event={event}
                    isCompact={
                      events.length > COMPACT_AFTER &&
                      event.requests !== undefined
                    }
                    onSelect={onSelect}
                  />
                  <div className="otari-gutter mb-2">
                    <div className="flex flex-wrap items-center gap-2 @md:pl-[6.75rem]">
                      <CopyForAgent
                        text={prompt}
                        isDisabled={
                          !!span?.requestGroupId &&
                          !!span.failure &&
                          usage.isFetching &&
                          !entry
                        }
                      />
                      {event.action?.to === "billing" && openBilling ? (
                        <button
                          type="button"
                          onClick={openBilling}
                          className="min-h-10 self-start rounded text-caption text-foreground underline outline-none focus-visible:otari-focus-ring pointer-coarse:min-h-11"
                        >
                          {event.action.label}
                        </button>
                      ) : null}
                    </div>
                  </div>
                </li>
              )
            })}
          </Collection>
        </div>
      )}
      {events.length > SHOWN && !isAllShown ? (
        <button
          type="button"
          onClick={() => setAllShown(true)}
          className="min-h-10 self-start rounded text-caption text-foreground underline outline-none focus-visible:otari-focus-ring pointer-coarse:min-h-11"
        >
          Show all {events.length}
        </button>
      ) : null}
    </section>
  )
}

// Where the gateway stepped in, each row opening the span it is about. This is
// what the panel shows before a span is picked: the API stores no request or
// response content, so there is no trace-level input or output to show instead.
export function GatewayPanel({
  gateway,
  trace,
  onSelect,
  cacheCallId,
  onCacheCallChange,
  isReturning = false,
}: {
  gateway: Gateway
  trace: Trace
  onSelect: (spanId: string) => void
  cacheCallId: string | null
  onCacheCallChange: (spanId: string) => void
  /** Set for the render that follows "Back to the session". */
  isReturning?: boolean
}) {
  return (
    <>
      <SessionAtAGlance
        stats={gateway.stats}
        cost={gateway.cost}
        context={gateway.context}
        servedBy={gateway.servedBy}
        promptCache={gateway.promptCache}
        cacheCallId={cacheCallId}
        onCacheCallChange={onCacheCallChange}
        onSelect={onSelect}
        isReturning={isReturning}
      />
      <Spend
        cost={gateway.cost}
        apiKeyId={gateway.apiKeyId}
        isAtApiPrices={gateway.isAtApiPrices}
      />
      {gateway.toolCosts ? (
        <CostByTool
          breakdown={gateway.toolCosts}
          total={gateway.cost}
          onSelect={onSelect}
        />
      ) : null}
      <SteppedIn
        key={trace.id}
        trace={trace}
        events={gateway.events}
        onSelect={onSelect}
      />
    </>
  )
}
