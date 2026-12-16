import type { TraceSearchCharge, TraceSearchChargeLine } from "@/client"
import {
  formatCost,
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

function billed(line: TraceSearchChargeLine) {
  if (line.per === "request") return "once per request"
  const units = formatNumber(line.units)
  if (line.per === "session") {
    const sessions = `${units} container ${line.units === 1 ? "session" : "sessions"}`
    if (line.cost === 0) return `${sessions}, not priced`
    return line.estimate ? `${sessions}, estimated` : sessions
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
              {formatCost(line.cost)}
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
