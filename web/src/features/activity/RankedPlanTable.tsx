import type { UsageEntry } from "@/client"
import { Chip } from "@/design-system/indicators/Chip"
import { formatRate } from "@/shared/helpers/format"
import {
  describeSkip,
  findPricingSelector,
  isSkippedAttempt,
} from "./activityModel"
import {
  describePlanReason,
  formatCostOrNoPrice,
  offeringLabel,
  splitSelector,
} from "./routingMove"

type PlanAttempt = NonNullable<
  NonNullable<UsageEntry["routing_plan"]>["attempts"]
>[number]

interface PlanRow {
  attempt: PlanAttempt
  row: UsageEntry | undefined
  /**
   * No row, and the plan was served before reaching it. A first choice a pin
   * ranked behind was passed over rather than not needed.
   */
  isNotNeeded: boolean
}

function describeOutcome(
  { row, isNotNeeded }: PlanRow,
  isComplete: boolean,
): string {
  if (row) {
    if (row.status === "success") return "served"
    if (row.status === "incomplete") return "interrupted"
    if (isSkippedAttempt(row)) return `skipped: ${describeSkip(row)}`
    return row.status_code === null
      ? "failed"
      : `failed, HTTP ${row.status_code}`
  }
  if (!isComplete) return "—"
  return isNotNeeded ? "not needed" : "not tried"
}

function describeCost(
  { row, isNotNeeded }: PlanRow,
  isComplete: boolean,
): string {
  if (row) {
    if (isSkippedAttempt(row)) return "no charge"
    // A failed attempt has no cost to price, so a null there says nothing of its rates.
    return row.cost === null && row.status !== "success"
      ? "not recorded"
      : formatCostOrNoPrice(row.cost)
  }
  if (!isComplete) return "—"
  return isNotNeeded ? "" : "not tried"
}

// A ranked plan in the order it was ranked, including the offerings that never
// ran, each with the rates it had when the request was routed. The middle lane
// says how each attempt went once one failed, and why each sits where it does
// otherwise.
export function RankedPlanTable({
  entry,
  firstChoice,
  sameModel: isSameModelPlan,
  attempts,
  rows,
  isComplete,
}: {
  /** The open row. */
  entry: UsageEntry
  firstChoice: string | null
  sameModel: boolean
  attempts: readonly PlanAttempt[]
  rows: readonly UsageEntry[]
  /** Whether `rows` is the whole group rather than the open row alone. */
  isComplete: boolean
}) {
  // A policy plan always records `same_model: false`, even when every target
  // serves one model from different providers.
  const sameModel =
    isSameModelPlan ||
    new Set(attempts.map((attempt) => splitSelector(attempt.selector).model))
      .size === 1
  const bySelector = new Map(rows.map((row) => [findPricingSelector(row), row]))
  const servedIndex = attempts.findIndex(
    (attempt) => bySelector.get(attempt.selector)?.status === "success",
  )
  const planRows: PlanRow[] = attempts.map((attempt, index) => ({
    attempt,
    row: bySelector.get(attempt.selector),
    isNotNeeded:
      !bySelector.has(attempt.selector) &&
      servedIndex >= 0 &&
      index > servedIndex &&
      attempt.selector !== firstChoice,
  }))
  // Decided from the open row, so the lane does not change while the rest of
  // the group loads, or stay wrong when that lookup fails.
  const showOutcome =
    attempts.every((attempt) => !attempt.reason) ||
    entry.routing_move === "fallback" ||
    entry.status !== "success" ||
    (entry.attempt_position ?? 1) > 1
  return (
    <div className="otari-collection otari-bleed overflow-x-auto overscroll-x-contain">
      <table
        className="w-full text-xs [&_tr>*:first-child]:pl-(--gutter) [&_tr>*:last-child]:pr-(--gutter)"
        aria-label={`Routing plan for ${entry.policy_name}`}
      >
        <thead>
          <tr className="border-b border-border-subtle">
            <th scope="col" className="px-3 py-1.5 text-left text-overline">
              #
            </th>
            <th scope="col" className="px-3 py-1.5 text-left text-overline">
              {sameModel ? "Provider" : "Model"}
            </th>
            <th scope="col" className="px-3 py-1.5 text-left text-overline">
              {showOutcome ? "Outcome" : "Why here"}
            </th>
            <th
              scope="col"
              className="px-3 py-1.5 text-right text-overline whitespace-nowrap"
            >
              Per 1M
            </th>
            <th
              scope="col"
              className="px-3 py-1.5 text-right text-overline whitespace-nowrap"
            >
              Cost
            </th>
          </tr>
        </thead>
        <tbody>
          {planRows.map((planRow, index) => {
            const { attempt, row, isNotNeeded } = planRow
            const isServed = row?.status === "success"
            const isFailed = row !== undefined && !isServed
            const cost = describeCost(planRow, isComplete)
            return (
              <tr
                key={attempt.selector}
                className={`border-t border-border-subtle align-top first:border-t-0 ${
                  isServed
                    ? "bg-primary-subtle"
                    : isNotNeeded
                      ? "text-muted"
                      : ""
                }`}
              >
                <td className="px-3 py-1.5 align-top tabular-nums">
                  {index + 1}
                </td>
                <td className="px-3 py-1.5 whitespace-nowrap">
                  <span className="flex items-center gap-2">
                    <span
                      className={`min-w-0 truncate ${isNotNeeded ? "" : "text-foreground"}`}
                      title={attempt.selector}
                    >
                      {offeringLabel(attempt.selector, sameModel)}
                    </span>
                    {row?.id === entry.id && !isServed ? (
                      <Chip className="shrink-0">this row</Chip>
                    ) : null}
                  </span>
                </td>
                {showOutcome ? (
                  <td
                    className={`px-3 py-1.5 ${isFailed ? "text-warning" : ""}`}
                  >
                    {describeOutcome(planRow, isComplete)}
                  </td>
                ) : (
                  <td
                    className={`px-3 py-1.5 ${
                      isServed && attempt.reason === "pinned" ? "text-info" : ""
                    }`}
                  >
                    {describePlanReason(attempt.reason) ?? "—"}
                  </td>
                )}
                <td
                  className={`px-3 py-1.5 text-right text-mono-caption whitespace-nowrap ${
                    attempt.rates ? "" : "text-muted"
                  }`}
                >
                  {/* Stacked, so the plan fits a narrow panel without scrolling. */}
                  {attempt.rates ? (
                    <>
                      <span className="block">
                        {formatRate(attempt.rates.input_per_million)}
                      </span>
                      <span className="block text-muted">
                        {formatRate(attempt.rates.output_per_million)}
                      </span>
                    </>
                  ) : (
                    "no price"
                  )}
                </td>
                <td
                  className={`px-3 py-1.5 text-right text-mono-caption whitespace-nowrap ${
                    isServed && row?.cost !== null ? "" : "text-muted"
                  }`}
                >
                  {cost}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
