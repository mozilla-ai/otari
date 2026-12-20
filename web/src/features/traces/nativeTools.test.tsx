import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { sessionRequests } from "./contextMap"
import { toTrace } from "./fromApi"
import { LogView } from "./LogView"
import { TraceTimelineView } from "./TraceTimelineView"
import { TraceTreeView } from "./TraceTreeView"
import { buildTraceTree } from "./traceModel"
import { buildTree, flattenTreeOrder, rolledUpCosts } from "./tree"
import { summarizeTrace } from "./types"

function fixture() {
  const model = traceSpan({
    span_id: "attempt",
    kind: "llm",
    parent_span_id: "step",
    model: "model",
    start_time: "2026-10-07T12:00:00Z",
    end_time: "2026-10-07T12:00:10Z",
    duration_ms: 10000,
    cost: 0.1,
  })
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
      outcome: "unknown",
      start_time: null,
      end_time: null,
      duration_ms: null,
      cost: null,
      attributes: {
        "otari.tool.executor": "provider",
        "otari.tool.timing_source": "unavailable",
        "otari.tool.ordinal": ordinal,
      },
    })
  const detail = traceDetail({
    turns: traceDetail()
      .turns.slice(0, 1)
      .map((turn) => ({ ...turn, step_ids: ["step"] })),
    spans: [
      search("native-z", 0),
      search("native-a", 1),
      model,
      traceSpan({
        span_id: "step",
        kind: "step",
        start_time: "2026-10-07T12:00:00Z",
        end_time: "2026-10-07T12:00:10Z",
      }),
    ],
  })
  return { detail, trace: toTrace(traceSummary(), detail) }
}

describe("provider-native observations", () => {
  it("preserves missing timing, exact parent, ordinal, and provider metadata through both trees", () => {
    const { trace, detail } = fixture()
    const search = trace.observations.find((o) => o.id === "native-z")
    expect(search).toMatchObject({
      timing: "unavailable",
      parentObservationId: "attempt",
      ordinal: 0,
      executor: "provider",
      provider: "anthropic",
      metadata: { "Tool type": "provider" },
    })
    expect(search).not.toHaveProperty("startMs")
    expect(search).not.toHaveProperty("endMs")
    expect(search?.explain?.sentence).toBe(
      "The model invoked web_search, run by its provider.",
    )
    expect(
      buildTraceTree(detail).turns[0].steps[0].children[0].children.map(
        (node) => node.span.span_id,
      ),
    ).toEqual(["native-z", "native-a"])
    const roots = buildTree(trace.observations)
    const model = flattenTreeOrder(roots).find(
      ({ node }) => node.obs.id === "attempt",
    )?.node
    expect(model?.children.map(({ obs }) => obs.id)).toEqual([
      "native-z",
      "native-a",
    ])
    const without = {
      ...trace,
      observations: trace.observations.filter((o) => o.executor !== "provider"),
    }
    expect(summarizeTrace(trace)).toEqual(summarizeTrace(without))
    expect(rolledUpCosts(roots).get("attempt")).toBe(0.1)
    expect(trace.gateway?.stats.tools).toContainEqual({
      tool: "web_search",
      calls: 2,
      runningMs: 0,
    })
  })

  it("combines gateway and native search counts without adding activity or cost", () => {
    const { detail } = fixture()
    const gateway = traceSpan({
      span_id: "gateway-search",
      kind: "tool",
      parent_span_id: "step",
      tool_name: "web_search",
      tool_type: "gateway",
      start_time: "2026-10-07T12:00:01Z",
      end_time: "2026-10-07T12:00:02Z",
      duration_ms: 1000,
    })
    const withNative = toTrace(traceSummary(), {
      ...detail,
      spans: [...detail.spans, gateway],
    })
    const without = toTrace(traceSummary(), {
      ...detail,
      spans: [
        ...detail.spans.filter((span) => span.tool_type !== "provider"),
        gateway,
      ],
    })
    expect(withNative.gateway?.stats.tools).toContainEqual({
      tool: "web_search",
      calls: 3,
      runningMs: 1000,
    })
    expect(withNative.gateway?.stats.time).toEqual(without.gateway?.stats.time)
    expect(withNative.gateway?.stats.activeMs).toEqual(
      without.gateway?.stats.activeMs,
    )
    expect(summarizeTrace(withNative)).toEqual(summarizeTrace(without))
    expect(sessionRequests(withNative.observations)).toEqual(
      sessionRequests(without.observations),
    )
  })

  it("leaves log offsets blank for untimed observations", () => {
    const { trace } = fixture()
    const unknown = {
      ...trace,
      observations: trace.observations.filter(
        (o) => o.timing === "unavailable",
      ),
    }
    render(<LogView trace={unknown} format="formatted" />)
    expect(screen.getAllByText("Timing unavailable")).toHaveLength(2)
    expect(screen.queryByText("0 ms")).not.toBeInTheDocument()
    expect(screen.queryByText(/NaN|Infinity/)).not.toBeInTheDocument()
  })

  it("keeps measured zero duration distinct", () => {
    const trace = toTrace(
      traceSummary(),
      traceDetail({
        turns: [],
        spans: [
          traceSpan({
            kind: "tool",
            start_time: "2026-10-07T12:00:00Z",
            end_time: "2026-10-07T12:00:00Z",
            duration_ms: 0,
          }),
        ],
      }),
    )
    expect(trace.observations[0]).toMatchObject({
      timing: "measured",
      startMs: 0,
      endMs: 0,
    })
  })

  it("supports tree selection, keyboard navigation, collapse, and search", async () => {
    const user = userEvent.setup()
    const { trace } = fixture()
    const select = vi.fn()
    const toggle = vi.fn()
    const props = {
      trace,
      selectedId: null,
      onSelect: select,
      onToggle: toggle,
      collapsed: new Set<string>(),
      query: "",
    }
    const { rerender } = render(<TraceTreeView {...props} />)
    const row = screen.getAllByRole("button", {
      name: "Tool, web_search, provider-run, Timing unavailable",
    })[0]
    expect(row).toBeDefined()
    await user.click(row)
    expect(select).toHaveBeenCalledWith("native-z")
    await user.keyboard("{ArrowDown}{Enter}")
    expect(select).toHaveBeenLastCalledWith("native-a")
    rerender(<TraceTreeView {...props} collapsed={new Set(["attempt"])} />)
    expect(
      screen.queryByRole("button", { name: /provider-run/ }),
    ).not.toBeInTheDocument()
    rerender(
      <TraceTreeView
        {...props}
        collapsed={new Set(["attempt"])}
        query="web_search"
      />,
    )
    expect(
      within(screen.getByRole("list", { name: "Search results" }))
        .getAllByRole("button")
        .map((button) => button.textContent),
    ).toHaveLength(2)
  })

  it("shows selectable untimed timeline rows without bars or zero durations", async () => {
    const user = userEvent.setup()
    const { trace } = fixture()
    const select = vi.fn()
    render(
      <TraceTimelineView
        trace={trace}
        selectedId={null}
        onSelect={select}
        collapsed={new Set()}
        query=""
      />,
    )
    const rows = screen.getAllByRole("button", {
      name: "Tool, web_search, provider-run, Timing unavailable",
    })
    expect(within(rows[0]).queryByText("0 ms")).not.toBeInTheDocument()
    expect(within(rows[0]).queryByRole("button")).not.toBeInTheDocument()
    await user.click(rows[0])
    expect(select).toHaveBeenCalledWith("native-z")
    await user.hover(within(rows[0]).getByText("Timing unavailable"))
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "The provider reported this tool call without execution timestamps.",
    )
    expect(screen.queryByText(/idle$/)).not.toBeInTheDocument()
  })

  it("does not invent activity for an unknown-only trace", () => {
    const { trace } = fixture()
    const unknown = {
      ...trace,
      observations: trace.observations.filter(
        (o) => o.timing === "unavailable",
      ),
    }
    expect(summarizeTrace(unknown).latencyMs).toBe(0)
    const { container } = render(
      <TraceTimelineView
        trace={unknown}
        selectedId={null}
        onSelect={() => {}}
        collapsed={new Set()}
        query=""
      />,
    )
    expect(container.innerHTML).not.toMatch(/NaN|Infinity/)
  })
})
