# Metrics

```text
Is it 3 to 5 headline numbers for the page? -> KpiStrip of KpiCell
Is it 1 or 2 numbers?                       -> a sentence in its own Section, above the rows
Is it a number's change over a period?      -> TrendChip
Is it a value against a limit?
 ├── Money                                  -> SpendMeter
 └── Anything else                          -> Meter
Is it a quantity over time?                 -> TrendChart, or Sparkline inside a cell
Is it parts of a whole, in order?           -> a stacked bar on ramp-1 to ramp-4
```

## KpiStrip and KpiCell

**A strip exists when the request asks for headline numbers and the rows below do not already show
them.** Three to five cells, and `columns` matches the count. When you have two, do not find a third: a
padded strip makes the reader check a number that answers nothing.

```tsx
// Correct
<KpiStrip isEmpty={!hasUsage} columns={4}>
  <KpiCell label="Spend" value={formatUsd(spend)} subline="Last 30 days"
    delta={<TrendChip fraction={change} polarity="down-is-good" />} />
  …
</KpiStrip>

// Incorrect: a strip over a 3-row table, whose rows already say it
<KpiStrip isEmpty={false} columns={3}>
  <KpiCell label="Active endpoints" value="2 of 3" subline="1 paused" /> …
</KpiStrip>
```

- `isEmpty` means **the page has no data in this range**. Every cell shortens together. Pass
  no `graphic` then: the strip does not take it away.
- `value` is a formatted string, from `@/shared/helpers/format`.
- **`subline` is what the number is measured over, or why it is missing**: `Last 30 days`. When you have
  nothing to say but the label again, change the label.
- `severity`, `delta` and `subline` share one line, and `subline` gives way first.
- `graphic` is a `Sparkline`, on the cells whose history matters. The others stay level without one.

## TrendChip

`fraction` is a ratio: `0.124` prints "+12.4%". `deltaFraction` computes it. `null` draws nothing, so never
wrap it in a condition.

`polarity` is `up-is-good`, `down-is-good` or `neutral` (the default). It picks the color, because a rising
cost is not good news.

```tsx
// Correct
<TrendChip fraction={change} polarity="down-is-good" caption="vs prior 30 days" />

// Incorrect: a rising bill, in green
<span className="text-success">▲ {formatPct(change)}</span>
```

## SpendMeter and Meter

`SpendMeter` takes `spent` and `allocated` and picks its own color: accent, then danger for the part
past 80%, then all danger when over. Never compute it. `spendState` returns `on-track`, `near-limit` or
`over`, for the words beside it. `Meter` takes a bare `fraction`. Both need an `ariaLabel`, because a
bar has no text. Print the figures beside the bar: `$42 of $100`.

`ProgressBar` is for a job that finishes. A limit is not progress.

## Charts

- `TrendChart` needs `ariaLabel` and `formatValue`. `Sparkline` is 32px tall.
- One series is the accent. More take `chart-cat-1` onward, in order, never cycled
  ([colors.md](colors.md)).
- `ChartLegend` draws nothing for one series. The heading names it.
- Never a box around a chart, and no gridline heavier than a hairline.
- Fewer than 3 points is not a trend. Print the numbers.
