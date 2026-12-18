import type {
  SavingsAmounts,
  SubagentSavingsPoint,
  SubagentSavingsTotals,
} from "@/client"
import type { StackedPoint } from "@/design-system/metrics/charts"
import { formatNumber, formatPct, formatSpend } from "@/shared/helpers/format"

/** How the money in a group of decisions was arrived at. */
export type Basis =
  | "Measured"
  | "Estimated"
  | "Mixed"
  | "Not priced"
  | "Not reported"

export function basisOf(amounts: SavingsAmounts): Basis {
  if (amounts.measured > 0 && amounts.estimated > 0) return "Mixed"
  if (amounts.measured > 0) return "Measured"
  if (amounts.estimated > 0) return "Estimated"
  // No subagent said what it consumed, which is not the same as a report
  // that could not be priced.
  if (amounts.with_outcome === 0) return "Not reported"
  return "Not priced"
}

/** The decisions whose outcome is priced on both sides: the ones the money counts. */
export const pricedCount = (amounts: SavingsAmounts) =>
  amounts.measured + amounts.estimated

/** What was paid: the subagents' own tokens and the recommendations. */
export const spentOn = (amounts: SavingsAmounts) =>
  amounts.actual_cost + amounts.router_cost

// Below this an amount prints as "$0.00", so it is neither a saving nor a loss.
const PRINTS_AS_ZERO = 0.00005

/** Whether a saving is a loss a reader can see, not one that prints as zero. */
export const isLoss = (netSaved: number) => netSaved <= -PRINTS_AS_ZERO

/** The share of the baseline cost that was saved, or null where nothing is priced. */
export function savedFraction(amounts: SavingsAmounts): number | null {
  if (pricedCount(amounts) === 0 || amounts.baseline_cost <= 0) return null
  if (Math.abs(amounts.net_saved) < PRINTS_AS_ZERO) return 0
  return amounts.net_saved / amounts.baseline_cost
}

/** A saving rate as text, or a dash where there is none. */
export function formatSavedRate(fraction: number | null): string {
  return fraction === null ? "—" : formatPct(fraction)
}

/** The saving per priced subagent, or null where nothing is priced. */
export function savedPerSubagent(amounts: SavingsAmounts): number | null {
  const priced = pricedCount(amounts)
  return priced === 0 ? null : amounts.net_saved / priced
}

/** A model without its `<provider>:` prefix, so both sides of a swap read alike. */
export function shortModel(name: string): string {
  // A `/` before the `:` means the prefix names a path, not a provider.
  return name.replace(/^[a-z0-9_-]+:/i, "")
}

type Swap = { baseline_model: string; ran_on: string }

/**
 * Whether a swap row's subagents ran on the model they would have started on:
 * the same name, or one side the other behind a provider prefix. Two names that
 * only end alike (`opus:low`, `haiku:low`) are two models.
 */
export function isKeptModel({ baseline_model, ran_on }: Swap) {
  return (
    baseline_model === ran_on ||
    shortModel(baseline_model) === ran_on ||
    baseline_model === shortModel(ran_on)
  )
}

/**
 * A swap's two names as a row shows them: without their provider prefixes,
 * unless that would make two different models read as one.
 */
export function swapNames(row: Swap): { baseline: string; ranOn: string } {
  const baseline = shortModel(row.baseline_model)
  const ranOn = shortModel(row.ran_on)
  return baseline === ranOn && !isKeptModel(row)
    ? { baseline: row.baseline_model, ranOn: row.ran_on }
    : { baseline, ranOn }
}

/** A saving with its sign, since a loss must read as one. */
export function formatSaved(value: number): string {
  const amount = formatSpend(Math.abs(value))
  return isLoss(value) ? `-${amount}` : amount
}

/** Which decisions the money counts and which it leaves out, as one sentence. */
export function coverageLine(totals: SubagentSavingsTotals): string {
  return [
    totals.measured > 0 ? `${formatNumber(totals.measured)} measured` : "",
    totals.estimated > 0 ? `${formatNumber(totals.estimated)} estimated` : "",
    totals.no_outcome > 0
      ? `${formatNumber(totals.no_outcome)} not reported`
      : "",
    totals.unpriced > 0 ? `${formatNumber(totals.unpriced)} not priced` : "",
  ]
    .filter(Boolean)
    .join(", ")
}

export const SPENT_KEY = "spent"
export const SAVED_KEY = "saved"
export const OVER_KEY = "over"

/**
 * The series as stacked bars: what was paid, and the saving on top of it, so a
 * bar's height is what the subagents would have cost. A bucket that lost money
 * has no saving to stack: what it paid over that cost is stacked instead, as a
 * part of its own.
 */
export function chartPoints(series: SubagentSavingsPoint[]): StackedPoint[] {
  return series.map((point) => {
    const over = Math.max(0, -point.net_saved)
    return {
      x: point.bucket_start,
      [SPENT_KEY]: spentOn(point) - over,
      [SAVED_KEY]: Math.max(0, point.net_saved),
      [OVER_KEY]: over,
    }
  })
}
