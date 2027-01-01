import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import {
  ChartLegend,
  ChartTooltip,
  releasedSelection,
  type SeriesDef,
  Sparkline,
  TrendChart,
} from "@/design-system/metrics/charts"

const COST_SERIES: SeriesDef[] = [
  { key: "cost", label: "Cost", color: "var(--color-primary)" },
]
const STACK_SERIES: SeriesDef[] = [
  { key: "success", label: "Succeeded", color: "var(--color-primary)" },
  { key: "errors", label: "Failed", color: "var(--color-danger)" },
]

describe("TrendChart", () => {
  it("tracks hovered buckets without a tooltip movement transition", async () => {
    const { container } = render(
      <TrendChart
        data={[
          { x: "Jul 19", cost: 400 },
          { x: "Jul 20", cost: 840.5 },
        ]}
        series={COST_SERIES}
        formatValue={(value) => `$${value}`}
        ariaLabel="cost per day"
      />,
    )
    const chart = container.querySelector(".recharts-wrapper")!
    vi.spyOn(chart, "getBoundingClientRect").mockReturnValue(
      new DOMRect(0, 0, 800, 300),
    )
    try {
      for (const [clientX, value] of [
        [200, "$400"],
        [600, "$840.5"],
      ] as const) {
        await act(async () => {
          fireEvent.mouseMove(chart, { clientX, clientY: 40 })
          await new Promise(requestAnimationFrame)
        })
        expect(screen.getByText(value)).toBeVisible()
        // Recharts owns the positioned wrapper, outside our tooltip content.
        expect(
          container.querySelector(".recharts-tooltip-wrapper"),
        ).toHaveStyle({
          transition: "",
        })
      }
      fireEvent.mouseLeave(chart)
      expect(
        container.querySelector(".recharts-tooltip-wrapper"),
      ).not.toBeVisible()
    } finally {
      vi.restoreAllMocks()
    }
  })

  it("sets axis ticks from the type scale rather than a raw px size", () => {
    const { container } = render(
      <TrendChart
        data={[
          { x: "2025-07-19T00:00:00Z", cost: 400 },
          { x: "2025-07-20T00:00:00Z", cost: 840.5 },
        ]}
        series={COST_SERIES}
        formatValue={(v: number) => `$${v}`}
        ariaLabel="cost per day"
        showYAxis
      />,
    )

    const ticks = container.querySelectorAll(
      "text.recharts-cartesian-axis-tick-value",
    )
    expect(ticks.length).toBeGreaterThan(0)
    for (const tick of ticks) {
      // `text-xs` is the scale's 12px floor; a `font-size` attribute here is
      // the raw value the class replaced.
      expect(tick.classList.contains("text-xs")).toBe(true)
      expect(tick.getAttribute("font-size")).toBeNull()
    }
  })

  it("renders a single-series recharts bar chart with one bar per point", () => {
    const { container } = render(
      <TrendChart
        data={[
          { x: "2025-07-19T00:00:00Z", cost: 400 },
          { x: "2025-07-20T00:00:00Z", cost: 840.5 },
        ]}
        series={COST_SERIES}
        formatValue={(v: number) => `$${v}`}
        ariaLabel="cost per day"
      />,
    )

    // The chart is labeled for screen readers and backed by recharts (the SVG
    // surface only exists when the library mounted and measured a size).
    expect(
      screen.getByRole("img", { name: "cost per day" }),
    ).toBeInTheDocument()
    expect(container.querySelector(".recharts-surface")).not.toBeNull()
    // One bar per data point, single series: nothing encoded by hue alone.
    expect(container.querySelectorAll(".recharts-bar-rectangle")).toHaveLength(
      2,
    )
  })

  it("renders one stacked rectangle per non-zero (series, point)", () => {
    const { container } = render(
      <TrendChart
        data={[
          { x: "2025-07-19T00:00:00Z", success: 10, errors: 2 },
          { x: "2025-07-20T00:00:00Z", success: 7, errors: 0 },
        ]}
        series={STACK_SERIES}
        formatValue={(v: number) => String(v)}
        ariaLabel="requests per day"
      />,
    )
    // The zero-height error segment on the second bucket draws nothing.
    expect(container.querySelectorAll(".recharts-bar-rectangle")).toHaveLength(
      3,
    )
  })

  it("labels the y axis with its own formatter and keeps the tooltip's", async () => {
    const { container } = render(
      <TrendChart
        data={[
          { x: "2025-07-19T00:00:00Z", cost: 320.96 },
          { x: "2025-07-20T00:00:00Z", cost: 840.5 },
        ]}
        series={COST_SERIES}
        formatValue={(v: number) => `$${v.toFixed(2)}`}
        formatYTick={(v: number) => `$${Math.round(v)}`}
        ariaLabel="cost per day"
        showYAxis
      />,
    )

    const ticks = [
      ...container.querySelectorAll(".recharts-yAxis-tick-labels text"),
    ]
    expect(ticks.length).toBeGreaterThan(0)
    for (const tick of ticks) {
      expect(tick.textContent).toMatch(/^\$\d+$/)
    }
    const chart = container.querySelector(".recharts-wrapper")!
    vi.spyOn(chart, "getBoundingClientRect").mockReturnValue(
      new DOMRect(0, 0, 800, 300),
    )
    fireEvent.mouseMove(chart, { clientX: 200, clientY: 40 })
    // The tooltip keeps the cents the axis drops.
    expect(await screen.findByText("$320.96")).toBeVisible()
  })

  it("is only brush-selectable when a handler and 2+ buckets exist", () => {
    const onSelect = vi.fn()
    const { rerender } = render(
      <TrendChart
        data={[
          { x: "a", cost: 1 },
          { x: "b", cost: 2 },
        ]}
        series={COST_SERIES}
        formatValue={String}
        ariaLabel="cost per day"
        onSelectRange={onSelect}
      />,
    )
    // Selectability is published as the role: a chart that owns drag selection
    // is a labeled group, a static one is an image.
    expect(
      screen.getByRole("group", { name: "cost per day" }),
    ).toBeInTheDocument()
    rerender(
      <TrendChart
        data={[{ x: "a", cost: 1 }]}
        series={COST_SERIES}
        formatValue={String}
        ariaLabel="cost per day"
        onSelectRange={onSelect}
      />,
    )
    expect(
      screen.getByRole("img", { name: "cost per day" }),
    ).toBeInTheDocument()
  })
})

describe("releasedSelection", () => {
  const press = (start: number, end: number, moved: boolean) => ({
    start,
    end,
    moved,
  })

  it("selects the one bucket a mouse click lands on", () => {
    expect(releasedSelection(press(2, 2, false), "release", 9)).toEqual([2, 2])
  })

  it("selects a dragged range in order, whichever way it was dragged", () => {
    expect(releasedSelection(press(5, 2, true), "release", 9)).toEqual([2, 5])
  })

  it("selects nothing when the pointer leaves without having dragged", () => {
    expect(releasedSelection(press(3, 3, false), "leave", 9)).toEqual([])
    expect(releasedSelection(press(3, 4, true), "leave", 9)).toEqual([3, 4])
  })

  it("selects nothing for a touch that never crossed a bucket", () => {
    // A finger that lands on the plot to scroll the page.
    expect(releasedSelection(press(4, 4, false), "touch", 9)).toEqual([])
  })

  it("selects for a touch that crossed a bucket, even one that came back", () => {
    expect(releasedSelection(press(1, 3, true), "touch", 9)).toEqual([1, 3])
    expect(releasedSelection(press(4, 4, true), "touch", 9)).toEqual([4, 4])
  })

  it("clamps to a series that shrank mid-press, and needs a press", () => {
    expect(releasedSelection(press(2, 8, true), "release", 5)).toEqual([2, 5])
    expect(releasedSelection(undefined, "release", 5)).toEqual([])
  })
})

describe("Sparkline", () => {
  it("renders a static recharts sparkline for KPI tiles", async () => {
    const { container } = render(
      <Sparkline values={[1, 3, 2, 5]} ariaLabel="Spend trend" />,
    )

    expect(screen.getByRole("img", { name: "Spend trend" })).toBeInTheDocument()
    expect(container.querySelector(".recharts-line")).not.toBeNull()
    expect(screen.getByRole("img", { name: "Spend trend" })).toHaveClass(
      "pointer-events-none",
    )
    expect(container.querySelector("svg")).not.toHaveAttribute("tabindex")
    expect(screen.queryByRole("application")).not.toBeInTheDocument()

    const chart = container.querySelector(".recharts-wrapper")!
    vi.spyOn(chart, "getBoundingClientRect").mockReturnValue(
      new DOMRect(0, 0, 400, 32),
    )
    try {
      await act(async () => {
        fireEvent.mouseMove(chart, { clientX: 150, clientY: 16 })
        await new Promise(requestAnimationFrame)
      })
      expect(
        container.querySelector(".recharts-active-dot"),
      ).not.toBeInTheDocument()
    } finally {
      vi.restoreAllMocks()
    }
  })
})

describe("ChartLegend", () => {
  it("labels every series of a multi-series chart", () => {
    render(<ChartLegend series={STACK_SERIES} />)
    expect(screen.getByText("Succeeded")).toBeInTheDocument()
    expect(screen.getByText("Failed")).toBeInTheDocument()
  })

  it("renders nothing for a single series (the title names it)", () => {
    const { container } = render(<ChartLegend series={COST_SERIES} />)
    expect(container).toBeEmptyDOMElement()
  })
})

describe("ChartTooltip", () => {
  const fmt = (v: number) => `$${v.toFixed(2)}`

  it("formats the active value with its label", () => {
    render(
      <ChartTooltip
        active
        label="Jul 20"
        payload={[{ value: 840.5 }]}
        formatValue={fmt}
      />,
    )
    expect(screen.getByText("Jul 20")).toBeInTheDocument()
    expect(screen.getByText("$840.50")).toBeInTheDocument()
  })

  it("renders a zero value rather than treating it as empty", () => {
    render(
      <ChartTooltip
        active
        label="Jul 20"
        payload={[{ value: 0 }]}
        formatValue={fmt}
      />,
    )
    expect(screen.getByText("$0.00")).toBeInTheDocument()
  })

  it("renders nothing when inactive, empty, or non-numeric", () => {
    const { container: inactive } = render(
      <ChartTooltip payload={[{ value: 5 }]} formatValue={fmt} />,
    )
    expect(inactive).toBeEmptyDOMElement()
    const { container: empty } = render(
      <ChartTooltip active payload={[]} formatValue={fmt} />,
    )
    expect(empty).toBeEmptyDOMElement()
    const { container: nonNumeric } = render(
      <ChartTooltip active payload={[{ value: "n/a" }]} formatValue={fmt} />,
    )
    expect(nonNumeric).toBeEmptyDOMElement()
  })

  it("lists per-series rows, hides zero rows, and totals a stack", () => {
    render(
      <ChartTooltip
        active
        label="2025-07-20T00:00:00Z"
        formatLabel={(iso) => iso.slice(0, 10)}
        payload={[
          { value: 10, name: "Succeeded", color: "#111" },
          { value: 5, name: "Retried", color: "#222" },
          { value: 0, name: "Failed", color: "#333" },
        ]}
        formatValue={(v) => String(v)}
        showTotal
      />,
    )
    expect(screen.getByText("2025-07-20")).toBeInTheDocument()
    expect(screen.getByText("Succeeded")).toBeInTheDocument()
    // The zero series row is hidden in a stack.
    expect(screen.queryByText("Failed")).toBeNull()
    expect(screen.getByText("Total").parentElement).toHaveTextContent(
      /^Total15$/,
    )
  })
})
