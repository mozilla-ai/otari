import { formatNumber } from "@/shared/helpers/format"
import type { OpenCodeSummary } from "./openCode"

type Cost = NonNullable<OpenCodeSummary["metadata"]["cost"]>
type Rates = Pick<Cost, "input" | "output" | "cache_read" | "cache_write">

function flag(value: boolean | undefined) {
  if (value === true) return "Supported"
  if (value === false) return "Not supported"
  return "Not listed"
}

// Cache prices can be smaller than the dashboard's four-decimal spend precision.
const rate = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumSignificantDigits: 17,
})

function rateRows(rates: Rates) {
  const rows: Array<[string, number]> = [
    ["Input", rates.input],
    ["Output", rates.output],
  ]
  if (rates.cache_read !== undefined)
    rows.push(["Cache read", rates.cache_read])
  if (rates.cache_write !== undefined)
    rows.push(["Cache write", rates.cache_write])
  return (
    <dl
      className={
        rows.length === 3 ? "grid grid-cols-3 gap-2" : "grid grid-cols-2 gap-2"
      }
    >
      {rows.map(([label, value]) => (
        <div key={label} className="flex min-w-0 flex-col gap-0.5">
          <dt className="text-caption text-subtle">{label}</dt>
          <dd className="text-mono-caption text-foreground tabular-nums [overflow-wrap:anywhere]">
            {rate.format(value)}
          </dd>
        </div>
      ))}
    </dl>
  )
}

export function OpenCodeModelSummary({
  summary,
}: {
  summary: OpenCodeSummary
}) {
  const { model, name, baseURL, metadata } = summary
  const label = name || model
  const showId = model !== label
  const limit = metadata.limit
  const cost = metadata.cost
  const tier = cost?.context_over_200k
  const efforts = Object.keys(metadata.variants)
  const inputModalities = metadata.modalities?.input
  const outputModalities = metadata.modalities?.output
  const modalities = metadata.modalities
    ? `${inputModalities?.join(" + ") ?? "Not listed"} → ${outputModalities?.join(" + ") ?? "Not listed"}`
    : "Not listed"
  const reasoning = efforts.length
    ? efforts.join(" · ")
    : flag(metadata.reasoning)
  const caps = [
    { label: "Tools", value: flag(metadata.tool_call) },
    { label: "Temperature", value: flag(metadata.temperature) },
    { label: "Modalities", value: modalities },
    { label: "Reasoning", value: reasoning },
  ]
  return (
    <section
      aria-label="OpenCode model summary"
      className="text-foreground flex flex-col gap-2.5 border border-border bg-surface p-3 sm:p-4"
    >
      <div className="flex min-w-0 flex-col gap-1">
        <p className="text-overline">Inside the generated config</p>
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="text-emphasis [overflow-wrap:anywhere]">
            {label}
          </span>
          {showId ? (
            <code className="text-mono-caption text-muted [overflow-wrap:anywhere]">
              {model}
            </code>
          ) : null}
        </div>
      </div>
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 border-t border-border-subtle pt-2">
        <span className="text-caption text-subtle">Endpoint</span>
        <code className="text-mono-caption text-foreground [overflow-wrap:anywhere]">
          {baseURL}
        </code>
      </div>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-2 border-t border-border-subtle pt-2">
        {limit ? (
          <>
            <div className="flex min-w-0 flex-col gap-0.5">
              <dt className="text-caption text-subtle">Context</dt>
              <dd className="text-mono-caption text-foreground tabular-nums [overflow-wrap:anywhere]">
                {formatNumber(limit.context)}
              </dd>
            </div>
            <div className="flex min-w-0 flex-col gap-0.5">
              <dt className="text-caption text-subtle">Output limit</dt>
              <dd className="text-mono-caption text-foreground tabular-nums [overflow-wrap:anywhere]">
                {formatNumber(limit.output)}
              </dd>
            </div>
          </>
        ) : (
          <div className="col-span-full flex min-w-0 flex-col gap-0.5">
            <dt className="text-caption text-subtle">Limits</dt>
            <dd className="text-caption text-subtle">Not listed</dd>
          </div>
        )}
      </dl>
      <div className="flex flex-col gap-2 border-t border-border-subtle pt-2">
        <p className="text-overline">USD per million tokens</p>
        {cost ? (
          <div className="flex flex-col gap-2">
            {tier ? (
              <p className="text-overline">Below 200,000 input tokens</p>
            ) : null}
            {rateRows(cost)}
            {tier ? (
              <div className="flex flex-col gap-2 border-t border-border-subtle pt-2">
                <p className="text-overline">200,000 input tokens or more</p>
                {rateRows(tier)}
              </div>
            ) : null}
          </div>
        ) : (
          <p className="text-caption text-subtle">Not listed</p>
        )}
      </div>
      <div className="text-caption flex flex-wrap gap-x-3 gap-y-1 border-t border-border-subtle pt-2">
        {caps.map(({ label, value }) => (
          <span key={label}>
            <span className="text-foreground font-semibold">{label}</span>{" "}
            {value}
          </span>
        ))}
      </div>
    </section>
  )
}
