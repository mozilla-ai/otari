import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { ChartLegend, TrendChart } from "@/design-system/metrics/charts"
import { KpiCell } from "@/design-system/metrics/KpiCell"
import { KpiStrip } from "@/design-system/metrics/KpiStrip"
import { Disclosure } from "@/design-system/navigation/Disclosure"
import { Segmented } from "@/design-system/navigation/Segmented"
import { useViewWorkspace } from "@/features/observe/viewWorkspace"
import { useCurrentOwner } from "@/features/organization/attribution"
import { SavingsBreakdowns } from "@/features/routerSavings/SavingsBreakdowns"
import {
  InstallPluginSetup,
  NoRouterSetup,
} from "@/features/routerSavings/SavingsSetup"
import {
  chartPoints,
  coverageLine,
  formatSaved,
  formatSavedRate,
  isLoss,
  OVER_KEY,
  pricedCount,
  SAVED_KEY,
  SPENT_KEY,
  savedFraction,
  savedPerSubagent,
  spentOn,
} from "@/features/routerSavings/savingsModel"
import {
  DEFAULT_PERIOD,
  figureLabel,
  periodFromUrl,
  usageRange,
  windowOf,
  windowWords,
} from "@/features/spend/period"
import { SpendPeriodPicker } from "@/features/spend/SpendPeriodPicker"
import { usePageClock } from "@/features/spend/usePageClock"
import { useSubagentSavings } from "@/shared/api/subagentSavings"
import {
  formatBucketTick,
  formatNumber,
  formatSpend,
  formatUsdHeadline,
} from "@/shared/helpers/format"
import { useUrlState } from "@/shared/helpers/urlState"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

const WHO = [
  { value: "", label: "Everyone" },
  { value: "me", label: "Just me" },
]

const URL_DEFAULTS = { period: DEFAULT_PERIOD, who: "" }

const WORKSPACE_UNREAD = new Error(
  "Your workspaces could not be read, so the savings cannot be shown. Reload the page to try again.",
)
const OWNER_UNREAD = new Error(
  "Your own usage could not be read, so your subagents cannot be told apart. Reload the page to try again.",
)

// A stacked bar is one part-to-whole, so it takes the ramp rather than the
// slots. Strongest last: the saving is what the page is about, and what was
// paid is the ground it stands on.
const SPENT_SERIES = {
  key: SPENT_KEY,
  label: "Spent",
  color: "var(--color-chart-ramp-4)",
}
const SAVED_SERIES = {
  key: SAVED_KEY,
  label: "Saved",
  color: "var(--color-chart-ramp-2)",
}
const OVER_SERIES = {
  key: OVER_KEY,
  label: "Over the baseline",
  color: "var(--color-chart-ramp-1)",
}

const LOSS = { status: "alert", word: "Loss" } as const

/**
 * What the subagent router saved: the tokens routed subagents consumed, priced
 * at the models they ran on and at the models they would have started on, less
 * what the recommendations cost. The server decides whose decisions the caller
 * reads, within the view's workspace; "Just me" narrows them to the caller's
 * own. A view of Routing, so the title above it is `RouterSavingsView`'s.
 */
export function RouterSavingsPage() {
  // One clock for the page's life, so its window and query key hold still.
  const [now, refreshClock] = usePageClock()
  const { get, patch } = useUrlState(URL_DEFAULTS)
  const owner = useCurrentOwner()
  const workspaceId = useViewWorkspace()
  const { isUnknown: isWorkspaceUnknown } = useSelectedWorkspace()

  const period = periodFromUrl(get("period"))
  const window = windowOf(period, now)
  const isMine = get("who") === "me"
  const savings = useSubagentSavings(
    {
      ...usageRange(window),
      bucket: window.bucket,
      workspace_id: workspaceId || undefined,
      user_id: isMine ? owner.ownerId || undefined : undefined,
    },
    // A read waits for the selected workspace, and "Just me" for the caller's
    // id: without either it is wider than the page says.
    workspaceId !== null && (!isMine || owner.ownerId !== ""),
  )

  // What the view shows and its two controls, with no heading of its own.
  const intro = (
    <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
      <p className="max-w-[38.75rem] text-pretty text-sm text-muted">
        What the subagent router saved, against the model each subagent would
        have started on.
      </p>
      <div className="flex shrink-0 flex-wrap items-center gap-3">
        <Segmented
          label="Whose subagents"
          size="md"
          options={WHO}
          value={isMine ? "me" : ""}
          onChange={(next) => patch({ who: next })}
        />
        <SpendPeriodPicker
          value={period}
          onChange={(next) => {
            refreshClock()
            patch({ period: next })
          }}
        />
      </div>
    </div>
  )

  // The read waits for a workspace that will not come: say so, not "Loading".
  if (workspaceId === null && isWorkspaceUnknown) {
    return (
      <div className="flex flex-col gap-6">
        {intro}
        <ErrorBanner error={WORKSPACE_UNREAD} />
      </div>
    )
  }

  // "Just me" with no id to narrow by: the read is held back, so it would
  // otherwise load forever. A roster that could not be read is not a caller
  // with nothing of their own.
  if (isMine && owner.ownerId === "") {
    return (
      <div className="flex flex-col gap-6">
        {intro}
        {owner.isPending ? (
          <PageLoading />
        ) : owner.isFailed ? (
          <ErrorBanner error={OWNER_UNREAD} />
        ) : (
          <EmptyState
            title="Nothing is recorded under your name"
            description="Your account has no requests of its own here yet, so there are no subagents to count as yours."
          />
        )}
      </div>
    )
  }

  const data = savings.data
  if (savings.isPending && !data) {
    return (
      <div className="flex flex-col gap-6">
        {intro}
        <PageLoading />
      </div>
    )
  }
  if (!data) {
    return (
      <div className="flex flex-col gap-6">
        {intro}
        <ErrorBanner error={savings.error} />
      </div>
    )
  }

  const { totals } = data
  const words = windowWords(window)
  if (totals.decisions === 0) {
    return (
      <div className="flex flex-col gap-6">
        {intro}
        <ErrorBanner error={savings.error} />
        {data.recommender_available ? (
          <InstallPluginSetup window={words} />
        ) : (
          <NoRouterSetup />
        )}
      </div>
    )
  }

  const priced = pricedCount(totals)
  const hasMoney = priced > 0
  const isEstimate = totals.estimated > 0
  const hasLoss = hasMoney && isLoss(totals.net_saved)
  const fraction = savedFraction(totals)
  const perSubagent = savedPerSubagent(totals)
  const points = chartPoints(data.series)
  // Named in the legend only where a bucket has it to show.
  const chartSeries = points.some((point) => Number(point[OVER_KEY]) > 0)
    ? [SPENT_SERIES, SAVED_SERIES, OVER_SERIES]
    : [SPENT_SERIES, SAVED_SERIES]

  return (
    <div className="flex flex-col gap-6">
      {intro}
      <ErrorBanner error={savings.error} />
      {totals.with_outcome === 0 ? (
        <InfoBanner>
          No subagent has reported what it consumed {words}, so there is no
          saving to show yet. The otari-router plugin reports from version
          0.2.0.
        </InfoBanner>
      ) : null}
      <KpiStrip isEmpty={!hasMoney} columns={4}>
        <KpiCell
          label="Saving rate"
          value={formatSavedRate(fraction)}
          severity={hasLoss ? LOSS : undefined}
          subline={
            hasMoney
              ? `${formatSpend(spentOn(totals))} instead of ${formatSpend(totals.baseline_cost)}`
              : "No priced outcome yet"
          }
        />
        <KpiCell
          label={figureLabel("Saved", window)}
          value={hasMoney ? formatSaved(totals.net_saved) : "—"}
          severity={hasLoss ? LOSS : undefined}
          subline={
            !hasMoney
              ? "No priced outcome yet"
              : isEstimate
                ? "Estimated"
                : "Measured"
          }
        />
        <KpiCell
          label="Per subagent"
          value={perSubagent === null ? "—" : formatSaved(perSubagent)}
          subline={`${formatNumber(priced)} counted`}
        />
        <KpiCell
          label="Router cost"
          value={formatSpend(totals.router_cost)}
          subline={`${formatNumber(totals.decisions)} ${totals.decisions === 1 ? "recommendation" : "recommendations"}`}
        />
      </KpiStrip>
      {/* Whole, on a line of its own: a cell's subline truncates, and this is
          what says which recommendations the money leaves out. */}
      <p className="text-sm text-muted">
        Of {formatNumber(totals.decisions)}{" "}
        {totals.decisions === 1 ? "recommendation" : "recommendations"}:{" "}
        {coverageLine(totals)}.
        {totals.router_unanswered > 0
          ? ` ${formatNumber(totals.router_unanswered)} more ${totals.router_unanswered === 1 ? "request" : "requests"} went unanswered.`
          : null}
      </p>
      {hasMoney ? (
        <section aria-label="Over time" className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-title">Over time</h2>
            <ChartLegend series={chartSeries} />
          </div>
          <TrendChart
            data={points}
            series={chartSeries}
            formatValue={formatSpend}
            // Dollars on the axis, without the cents a 52px axis clips.
            formatYTick={formatUsdHeadline}
            formatXTick={(x) => formatBucketTick(x, window.bucket)}
            ariaLabel={`What routed subagents cost and saved per ${window.bucket}`}
            showYAxis
          />
          <p className="text-sm text-muted">
            A bar's height is what the subagents would have cost. A{" "}
            {window.bucket} that lost money adds what it spent over that.
          </p>
        </section>
      ) : null}
      <SavingsBreakdowns
        byAgentType={data.by_agent_type}
        bySwap={data.by_swap}
        windowWords={words}
      />
      <section aria-label="How this is counted" className="max-w-prose">
        <Disclosure heading="How this is counted" isFlush>
          <div className="flex flex-col gap-2 text-sm text-muted">
            <p>
              The baseline is the model a subagent would have started on without
              the router: the one it asked for, or else its parent's. A subagent
              type that sets its own model can read high.
            </p>
            <p>
              Both costs price the same tokens at this deployment's rates.
              Another model would not have used exactly those tokens, so a
              figure marked estimated is an estimate.
            </p>
            <p>
              Every recommendation's cost comes off, so a saving can be
              negative.
            </p>
          </div>
        </Disclosure>
      </section>
    </div>
  )
}
