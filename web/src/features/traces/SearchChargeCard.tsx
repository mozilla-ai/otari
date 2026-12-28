import type { TraceSearchCharge, TraceSearchChargeLine } from "@/client"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import {
  formatMoney,
  formatNumber,
  formatUnitRate,
} from "@/shared/helpers/format"

// What settlement charged for one search, read off its model request's usage
// row. It sits beside the token-cost estimate and is never added to a total:
// the request's own cost already holds it.
export function SearchChargeCard({ charge }: { charge: TraceSearchCharge }) {
  return (
    <section className="flex flex-col gap-2">
      <h3 className="text-overline">Search charge</h3>
      <p className="text-body">
        <span className="text-mono-caption font-normal">
          {formatUnitRate(charge.amount)}
        </span>{" "}
        <span className="text-caption text-subtle">
          charged for this search
        </span>
      </p>
      <p className="text-caption text-subtle">
        Based on the settled charge for this request under{" "}
        <span className="text-mono-caption">{charge.label}</span>. Already
        included in the request total.
      </p>
    </section>
  )
}

function sessionHint(line: TraceSearchChargeLine) {
  if (line.cost > 0) {
    return "Otari uses a custom session rate or the provider’s minimum charge. Actual costs can vary with container size, duration, and reuse."
  }
  const reason =
    line.label === "anthropic:code_execution"
      ? "Anthropic doesn't report how much of its monthly free allowance remains, so Otari applies no default price."
      : "Otari applied no session charge."
  return `${reason} Set a custom rate for ${line.label} to include future sessions in spending.`
}

function billed(line: TraceSearchChargeLine) {
  if (line.per === "request") return "once per request"
  const units = formatNumber(line.units)
  if (line.per === "session") {
    const sessions = `${units} container ${line.units === 1 ? "session" : "sessions"}`
    if (line.cost === 0 && line.rate_priced) return sessions
    if (line.cost > 0 && !line.estimate) return sessions
    return (
      <Tooltip content={sessionHint(line)} delay={0}>
        {(props) => (
          <button
            type="button"
            {...props}
            className="text-left underline decoration-dotted decoration-control-border underline-offset-4"
          >
            {sessions}, {line.cost === 0 ? "not priced" : "estimated"}
          </button>
        )}
      </Tooltip>
    )
  }
  return `${units} ${line.units === 1 ? "search" : "searches"}`
}

// The web search and provider code lines a model request's usage row settled,
// which carry a charge no node can: one billed per request or per container
// session, or units the nodes do not add up to.
export function SearchChargeLinesCard({
  lines,
}: {
  lines: TraceSearchChargeLine[]
}) {
  return (
    <section className="flex flex-col gap-2">
      <h3 className="text-overline">Tool charges</h3>
      <dl className="grid grid-cols-[auto_auto_1fr] items-baseline gap-x-4 gap-y-1.5">
        {lines.map((line) => (
          <div key={line.label} className="contents">
            <dt className="text-mono-caption">{line.label}</dt>
            <dd className="text-right text-mono-caption">
              {formatMoney(line.cost)}
            </dd>
            <dd className="text-caption text-subtle">{billed(line)}</dd>
          </div>
        ))}
      </dl>
      <p className="text-caption text-subtle">
        Part of this request&apos;s cost, as its usage row settled it.
      </p>
    </section>
  )
}
