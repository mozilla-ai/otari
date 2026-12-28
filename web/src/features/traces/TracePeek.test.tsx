import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { toTrace } from "./fromApi"
import { TracePeek } from "./TracePeek"

// The peek remembers its view in localStorage, so no test may inherit one.
afterEach(() => {
  window.localStorage.clear()
})

it("shows provider-run details and unavailable timing without opening private content", async () => {
  const user = userEvent.setup()
  const trace = toTrace(
    traceSummary(),
    traceDetail({
      turns: [],
      spans: [
        traceSpan({
          span_id: "native",
          kind: "tool",
          tool_name: "web_search",
          tool_type: "provider",
          provider: "anthropic",
          outcome: "unknown",
          start_time: null,
          end_time: null,
          duration_ms: null,
          cost: null,
          content_private: true,
          content: {},
          attributes: {
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": 0,
          },
        }),
      ],
    }),
  )
  render(<TracePeek trace={trace} initialSpanId="native" onClose={() => {}} />)
  expect(
    screen.getByText("The model invoked web_search, run by its provider."),
  ).toBeInTheDocument()
  expect(screen.getAllByText("provider-run").length).toBeGreaterThan(0)
  expect(screen.queryByText("0 ms")).not.toBeInTheDocument()
  expect(screen.queryByRole("link", { name: /log/i })).not.toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Attributes" }))
  expect(screen.getByText("Tool type").nextElementSibling).toHaveTextContent(
    "provider",
  )
  expect(screen.queryByText("Start")).not.toBeInTheDocument()
  expect(screen.getAllByText("Timing unavailable").length).toBeGreaterThan(0)
})

describe("remembered navigator view", () => {
  const renderPeek = () =>
    render(
      <QueryClientProvider
        client={
          new QueryClient({ defaultOptions: { queries: { retry: false } } })
        }
      >
        <TracePeek
          trace={toTrace(traceSummary(), traceDetail())}
          onClose={() => {}}
        />
      </QueryClientProvider>,
    )
  const timeline = () => screen.queryByRole("list", { name: "Timeline" })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("starts on Tree for someone who never chose", () => {
    renderPeek()
    expect(screen.getByRole("radio", { name: "Tree" })).toBeChecked()
    expect(timeline()).not.toBeInTheDocument()
  })

  it("opens the next peek on the view chosen in the last one", async () => {
    const user = userEvent.setup()
    const first = renderPeek()
    await user.click(screen.getByRole("radio", { name: "Timeline" }))
    expect(timeline()).toBeInTheDocument()
    first.unmount()

    renderPeek()
    expect(screen.getByRole("radio", { name: "Timeline" })).toBeChecked()
    expect(timeline()).toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: "Tree" }))
    cleanup()
    renderPeek()
    expect(screen.getByRole("radio", { name: "Tree" })).toBeChecked()
  })

  it("falls back to Tree on a stored value it does not know", () => {
    window.localStorage.setItem("otari.traces.navView", "gantt")
    renderPeek()
    expect(screen.getByRole("radio", { name: "Tree" })).toBeChecked()
  })

  it("leaves room for the resize handle beside the tree scrollbar", () => {
    renderPeek()
    const scroller = screen.getByRole("list", { name: "Spans" }).parentElement
    expect(scroller).toHaveClass("md:mr-2")
    expect(
      screen.getByRole("separator", { name: "Resize navigation pane" }),
    ).toBeInTheDocument()
  })

  it("still switches, and starts on Tree, when storage is blocked", async () => {
    const user = userEvent.setup()
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })
    renderPeek()
    expect(screen.getByRole("radio", { name: "Tree" })).toBeChecked()
    await user.click(screen.getByRole("radio", { name: "Timeline" }))
    expect(screen.getByRole("radio", { name: "Timeline" })).toBeChecked()
    expect(timeline()).toBeInTheDocument()
  })
})
