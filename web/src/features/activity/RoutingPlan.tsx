import type { UsageEntry } from "@/client"
import { Chip } from "@/design-system/indicators/Chip"
import { useRequestGroups } from "@/shared/api/usage"
import {
  describeAttemptOutcome,
  describeSelectionReason,
  findPricingSelector,
  formatLatencyCell,
  formatUSD,
  sortPlanRows,
} from "./activityModel"
import { RankedPlanTable } from "./RankedPlanTable"

// The whole plan behind one routed request: every candidate that ran, in order,
// with the one that served marked. This is the answer to "a fallback fired, so
// what actually served me", which no single row can give.
export function RoutingPlan({ entry }: { entry: UsageEntry }) {
  const groupId = entry.request_group_id
  const groupIds = groupId ? [groupId] : []
  const group = useRequestGroups(groupIds)
  // Only rows of this row's own group are the plan. The lookup keeps previous data
  // across a key change, so this is what stops another request's plan from ever
  // being narrated as this one's, whatever the detail panel does with mounting.
  const siblings = groupId
    ? (group.data ?? []).filter((row) => row.request_group_id === groupId)
    : []
  // Falls back to the row itself while the lookup is in flight (and for a
  // pre-`request_group_id` row, which has no siblings to find), so the section
  // never flashes empty and never claims a one-attempt plan it did not read.
  const attempts = sortPlanRows(siblings.length ? siblings : [entry])
  const isComplete = siblings.length > 0
  const served = attempts.find((attempt) => attempt.status === "success")
  const total = entry.attempt_count ?? attempts.length
  // A stream that ended without its final usage settles as incomplete: the
  // request did reach that candidate, so it is an outcome rather than none.
  const interrupted = attempts.find(
    (attempt) => attempt.status === "incomplete",
  )
  // Every row of the request carries the same record, so the open row's is the
  // plan's. `declined` is the router's own words for why it did not choose.
  const dropped = entry.routing_plan?.dropped ?? []
  const declined = entry.routing_plan?.declined ?? null
  // A ranked plan lists every offering it ranked, so it is the table whenever
  // each attempt row has its place in it. The first choice's own row carries no
  // ranking, so it reads the plan off the row that served.
  const ranking = entry.routing_plan?.attempts?.length
    ? entry.routing_plan
    : siblings.find((row) => row.routing_plan?.attempts?.length)?.routing_plan
  const planAttempts = ranking?.attempts ?? []
  const isRanked =
    planAttempts.length > 0 &&
    attempts.every((attempt) =>
      planAttempts.some(
        (planned) => planned.selector === findPricingSelector(attempt),
      ),
    )

  // "Loading" only while a lookup is actually outstanding: a failed lookup, or a row
  // that carries no group to look up, would otherwise sit on that line forever.
  const summary = !isComplete
    ? group.isError
      ? "Could not load this request's other attempts."
      : entry.request_group_id
        ? "Loading the rest of this request's attempts…"
        : "This row carries no request group, so its other attempts cannot be found."
    : served
      ? `Served by attempt ${served.attempt_position ?? "?"} of ${total}: ${findPricingSelector(served)}`
      : attempts.some((attempt) => attempt.status === "error")
        ? "No candidate served this request."
        : interrupted
          ? `Attempt ${interrupted.attempt_position ?? "?"} of ${total} was interrupted: ${findPricingSelector(interrupted)}`
          : "This request has no outcome row yet."

  return (
    <div className="flex flex-col gap-2">
      <span className="text-overline">Routing plan · {entry.policy_name}</span>
      {isRanked && entry.routing_move && isComplete && served ? null : (
        <span className="text-sm text-foreground">{summary}</span>
      )}
      {isRanked ? (
        <RankedPlanTable
          entry={entry}
          firstChoice={ranking?.first_choice ?? null}
          sameModel={ranking?.same_model ?? false}
          attempts={planAttempts}
          rows={attempts}
          isComplete={isComplete}
        />
      ) : (
        <div className="otari-collection otari-bleed overflow-x-auto overscroll-x-contain">
          <table
            className="w-full text-xs whitespace-nowrap [&_tr>*:first-child]:pl-(--gutter) [&_tr>*:last-child]:pr-(--gutter)"
            aria-label={`Routing plan for ${entry.policy_name}`}
          >
            {/* No `text-muted` here: `text-overline` on each `<th>` sets the color
              itself, so a second declaration on the parent is one more place to
              keep in step for no effect. */}
            <thead>
              <tr className="border-b border-border-subtle">
                <th scope="col" className="px-3 py-1.5 text-left text-overline">
                  #
                </th>
                <th scope="col" className="px-3 py-1.5 text-left text-overline">
                  Target
                </th>
                <th scope="col" className="px-3 py-1.5 text-left text-overline">
                  Selected as
                </th>
                <th scope="col" className="px-3 py-1.5 text-left text-overline">
                  Outcome
                </th>
                {/* Every attempt's `latency_ms` is measured from the start of the
                  request, not from the start of that attempt, so this is the same
                  "Total time" the row column shows, not a per-candidate duration. */}
                <th
                  scope="col"
                  className="px-3 py-1.5 text-right text-overline"
                >
                  Total time
                </th>
                <th
                  scope="col"
                  className="px-3 py-1.5 text-right text-overline"
                >
                  Cost
                </th>
              </tr>
            </thead>
            <tbody>
              {attempts.map((attempt) => (
                <tr
                  key={attempt.id}
                  className={`border-t border-border-subtle first:border-t-0 ${
                    attempt.status === "success" ? "bg-primary-subtle" : ""
                  }`}
                >
                  <td className="px-3 py-1.5 tabular-nums">
                    {attempt.attempt_position ?? "?"}
                  </td>
                  {/* Takes the width the other lanes leave and cuts a long target
                    short, so Total time and Cost stay on screen. The summary
                    above names the served target in full. */}
                  <td className="w-full max-w-0 px-3 py-1.5 text-foreground">
                    <span className="flex items-center gap-2">
                      <span
                        className="min-w-0 truncate"
                        title={findPricingSelector(attempt)}
                      >
                        {findPricingSelector(attempt)}
                      </span>
                      {attempt.id === entry.id ? (
                        <Chip className="shrink-0">this row</Chip>
                      ) : null}
                    </span>
                  </td>
                  <td className="px-3 py-1.5">
                    {describeSelectionReason(attempt.selection_reason) ?? "—"}
                  </td>
                  <td
                    className={`px-3 py-1.5 ${attempt.status === "success" ? "" : "text-warning"}`}
                  >
                    {describeAttemptOutcome(attempt)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {formatLatencyCell(attempt.latency_ms)}
                  </td>
                  <td className="px-3 py-1.5 text-right tabular-nums">
                    {formatUSD(attempt.cost)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <span className="text-caption">
        {isRanked
          ? "Each provider's price per million tokens when this request was routed, input above output. Charges reflect recorded usage for each attempt."
          : "Cost and tool charges settle on the attempt that served, so a failed attempt carries its tokens and no charge."}
      </span>
      {/* What never became an attempt: no row exists for these, so this list is the
          only place the plan can account for them. */}
      {dropped.length > 0 ? (
        <div className="flex flex-col gap-1">
          <span id="routing-plan-left-out" className="text-overline">
            Left out
          </span>
          <ul
            aria-labelledby="routing-plan-left-out"
            className="flex flex-col gap-1 text-sm"
          >
            {dropped.map((item) => (
              <li key={`${item.selector}:${item.reason}`}>
                <span className="text-foreground">{item.selector}</span>
                <span className="text-muted"> · {item.detail}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {declined === null ? null : (
        <span className="text-caption">
          The router did not choose: {declined}
        </span>
      )}
    </div>
  )
}
