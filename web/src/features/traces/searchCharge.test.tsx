import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { toTrace } from "./fromApi"
import { SearchChargeCard, SearchChargeLinesCard } from "./SearchChargeCard"
import { TraceTreeView } from "./TraceTreeView"
import { buildTree, rolledUpCosts } from "./tree"
import { summarizeTrace } from "./types"

const LINE = {
  label: "anthropic:web_search",
  units: 2,
  cost: 0.02,
  per: "search" as const,
  rate_priced: true,
  estimate: false,
}
const CHARGE = {
  amount: 0.01,
  label: "anthropic:web_search",
  basis: "settled_rate" as const,
}

function detail({ charged }: { charged: boolean }) {
  const search = (id: string, ordinal: number) =>
    traceSpan({
      span_id: id,
      parent_span_id: "attempt",
      kind: "tool",
      name: "execute_tool",
      operation: "execute_tool",
      tool_name: "web_search",
      tool_type: "provider",
      provider: "anthropic",
      outcome: "ok",
      start_time: null,
      end_time: null,
      duration_ms: null,
      cost: null,
      search_charge: charged ? CHARGE : null,
      attributes: {
        "otari.tool.executor": "provider",
        "otari.tool.timing_source": "unavailable",
        "otari.tool.ordinal": ordinal,
      },
    })
  return traceDetail({
    turns: traceDetail()
      .turns.slice(0, 1)
      .map((turn) => ({ ...turn, step_ids: ["step"] })),
    spans: [
      search("native-a", 0),
      search("native-b", 1),
      traceSpan({
        span_id: "attempt",
        kind: "llm",
        parent_span_id: "step",
        model: "model",
        start_time: "2026-10-07T12:00:00Z",
        end_time: "2026-10-07T12:00:10Z",
        duration_ms: 10000,
        cost: 0.1,
        search_charge_lines: charged ? [LINE] : [],
      }),
      traceSpan({
        span_id: "step",
        kind: "step",
        start_time: "2026-10-07T12:00:00Z",
        end_time: "2026-10-07T12:00:10Z",
      }),
    ],
  })
}

describe("search charges", () => {
  it("carries each node's charge and its model request's lines, and changes no total", () => {
    const charged = toTrace(traceSummary(), detail({ charged: true }))
    const plain = toTrace(traceSummary(), detail({ charged: false }))

    const byId = new Map(charged.observations.map((o) => [o.id, o]))
    expect(byId.get("native-a")?.searchCharge).toEqual(CHARGE)
    expect(byId.get("attempt")?.searchChargeLines).toEqual([LINE])
    expect(
      plain.observations.find((o) => o.id === "native-a")?.searchCharge,
    ).toBeUndefined()
    expect(
      plain.observations.find((o) => o.id === "attempt")?.searchChargeLines,
    ).toBeUndefined()
    expect(summarizeTrace(charged)).toEqual(summarizeTrace(plain))
    expect(rolledUpCosts(buildTree(charged.observations))).toEqual(
      rolledUpCosts(buildTree(plain.observations)),
    )
  })

  it.each(["", "web_search"])(
    "shows a charged search's settled rate with filter %j",
    (query) => {
      const trace = toTrace(traceSummary(), detail({ charged: true }))
      render(
        <TraceTreeView
          trace={trace}
          selectedId={null}
          onSelect={() => {}}
          onToggle={() => {}}
          collapsed={new Set()}
          query={query}
        />,
      )

      expect(screen.getAllByText("search $0.01")).toHaveLength(2)
    },
  )

  it.each(["", "web_search"])(
    "shows no unassigned search price with filter %j",
    (query) => {
      const trace = toTrace(traceSummary(), detail({ charged: false }))
      render(
        <TraceTreeView
          trace={trace}
          selectedId={null}
          onSelect={() => {}}
          onToggle={() => {}}
          collapsed={new Set()}
          query={query}
        />,
      )

      expect(screen.queryByText(/^search \$/)).not.toBeInTheDocument()
    },
  )

  it("shows what was charged for the search and explains it is included in the request total", () => {
    render(<SearchChargeCard charge={CHARGE} />)

    expect(
      screen.getByRole("heading", { name: "Search charge" }),
    ).toBeInTheDocument()
    expect(screen.getByText("$0.01")).toBeInTheDocument()
    expect(screen.getByText("charged for this search")).toBeInTheDocument()
    expect(
      screen.getByText(/Based on the settled charge for this request under/),
    ).toHaveTextContent("Already included in the request total.")
  })

  it("lists a model request's lines with their units, or once per request", () => {
    render(
      <SearchChargeLinesCard
        lines={[
          LINE,
          {
            label: "gemini:web_search",
            units: 1,
            cost: 0.035,
            per: "request",
            rate_priced: true,
            estimate: false,
          },
        ]}
      />,
    )

    expect(screen.getByText("2 searches")).toBeInTheDocument()
    expect(screen.getByText("once per request")).toBeInTheDocument()
    expect(screen.getByText("$0.035")).toBeInTheDocument()
  })

  it("explains estimated session costs on keyboard focus", async () => {
    const user = userEvent.setup()
    render(
      <SearchChargeLinesCard
        lines={[
          LINE,
          {
            label: "anthropic:code_execution",
            units: 1,
            cost: 0.004167,
            rate_priced: true,
            per: "session",
            estimate: true,
          },
        ]}
      />,
    )

    expect(
      screen.getByRole("heading", { name: "Tool charges" }),
    ).toBeInTheDocument()
    await user.tab()
    expect(screen.getByText("1 container session, estimated")).toHaveFocus()
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "container size, duration, and reuse",
    )
  })

  it("shows only the count and cost for a configured zero session rate", () => {
    render(
      <SearchChargeLinesCard
        lines={[
          {
            label: "anthropic:code_execution",
            units: 1,
            cost: 0,
            rate_priced: true,
            per: "session",
            estimate: true,
          },
        ]}
      />,
    )

    expect(screen.getByText("1 container session")).toBeInTheDocument()
    expect(screen.getByText("$0.00")).toBeInTheDocument()
    expect(screen.queryByRole("button")).not.toBeInTheDocument()
  })

  it("explains how to price Anthropic sessions on keyboard focus", async () => {
    const user = userEvent.setup()
    render(
      <SearchChargeLinesCard
        lines={[
          {
            label: "anthropic:code_execution",
            units: 2,
            cost: 0,
            rate_priced: false,
            per: "session",
            estimate: true,
          },
        ]}
      />,
    )

    await user.tab()
    expect(screen.getByText("2 container sessions, not priced")).toHaveFocus()
    const tooltip = await screen.findByRole("tooltip")
    expect(tooltip).toHaveTextContent("monthly free allowance")
    expect(tooltip).toHaveTextContent(
      "custom rate for anthropic:code_execution",
    )
  })
})
