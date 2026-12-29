import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { toTrace } from "./fromApi"
import { TracePeek } from "./TracePeek"
import type { Trace } from "./types"

function manyCalls(traceId: string, count: number): Trace {
  const start = Date.parse("2026-10-07T12:00:00Z")
  const at = (seconds: number) => new Date(start + seconds * 1000).toISOString()
  const spans = Array.from({ length: count }, (_, i) =>
    traceSpan({
      span_id: `${traceId}-llm-${String(i + 1).padStart(3, "0")}`,
      kind: "llm",
      name: "chat",
      model: "gpt-5",
      input_tokens: 1_000,
      cache_read_tokens: 500,
      start_time: at(i + 1),
      end_time: at(i + 2),
    }),
  )
  return toTrace(traceSummary({ trace_id: traceId }), traceDetail({ spans }))
}

function Peek({ trace }: { trace: Trace }) {
  return (
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <TracePeek trace={trace} onClose={() => {}} />
    </QueryClientProvider>
  )
}

afterEach(() => {
  window.localStorage.clear()
})

describe("TracePeek prompt cache", () => {
  it("places the section after Cost and opens the selected model call", async () => {
    const user = userEvent.setup()
    const onSpanChange = vi.fn()
    const detail = traceDetail({
      truncated: true,
      spans: [
        traceSpan({
          span_id: "step-1",
          kind: "step",
          opens_turn: true,
          start_time: "2026-10-07T12:00:00Z",
          end_time: "2026-10-07T12:00:10Z",
        }),
        traceSpan({
          span_id: "llm-a",
          parent_span_id: "step-1",
          kind: "llm",
          name: "chat",
          model: "gpt-5",
          input_tokens: 100_000,
          cache_read_tokens: 90_000,
          start_time: "2026-10-07T12:00:01Z",
          end_time: "2026-10-07T12:00:02Z",
        }),
        traceSpan({
          span_id: "llm-b",
          parent_span_id: "step-1",
          kind: "llm",
          name: "chat",
          model: "gpt-5-mini",
          input_tokens: 10_000,
          cache_read_tokens: 0,
          start_time: "2026-10-07T12:00:03Z",
          end_time: "2026-10-07T12:00:04Z",
        }),
      ],
    })
    detail.turns = [{ ...detail.turns[0], step_ids: ["step-1"], llm_calls: 2 }]
    const trace = toTrace(traceSummary(), detail)
    render(
      <QueryClientProvider
        client={
          new QueryClient({ defaultOptions: { queries: { retry: false } } })
        }
      >
        <TracePeek
          trace={trace}
          onClose={() => {}}
          onSpanChange={onSpanChange}
        />
      </QueryClientProvider>,
    )

    const cacheHeading = screen.getByRole("heading", { name: /^Prompt cache/ })
    expect(screen.getByText("Partial trace")).toBeInTheDocument()
    expect(
      screen.getByRole("button", {
        name: /^Call 1 · gpt-5 · 100,000 input tokens/,
      }),
    ).toBeInTheDocument()
    expect(
      cacheHeading.compareDocumentPosition(
        screen.getByRole("heading", { name: /^Cost/ }),
      ) & Node.DOCUMENT_POSITION_PRECEDING,
    ).toBeTruthy()

    await user.click(
      screen.getByRole("button", { name: /^Call 2 · gpt-5-mini/ }),
    )

    expect(onSpanChange).toHaveBeenCalledWith("llm-b")
    expect(
      screen.queryByRole("heading", { name: /^Prompt cache/ }),
    ).not.toBeInTheDocument()
  })

  it("remembers the chosen call across opening it and returning to the session", async () => {
    const user = userEvent.setup()
    const { rerender } = render(<Peek trace={manyCalls("trace-a", 60)} />)
    const readout = () => screen.getByTestId("prompt-cache-call-readout")
    expect(readout()).toHaveTextContent(/^Call 1 ·/)

    await user.click(screen.getByRole("button", { name: /^Call 4 · gpt-5/ }))
    expect(
      screen.queryByRole("heading", { name: /^Prompt cache/ }),
    ).not.toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: /^Trace, / }))
    expect(readout()).toHaveTextContent(/^Call 4 ·/)

    rerender(<Peek trace={manyCalls("trace-a", 60)} />)
    expect(readout()).toHaveTextContent(/^Call 4 ·/)

    rerender(<Peek trace={manyCalls("trace-b", 60)} />)
    expect(readout()).toHaveTextContent(/^Call 1 ·/)
  })

  it("returns from an opened call to the session panel in one press", async () => {
    const user = userEvent.setup()
    render(<Peek trace={manyCalls("trace-a", 60)} />)

    await user.click(screen.getByRole("button", { name: /^Call 42 · gpt-5/ }))
    expect(
      screen.queryByRole("heading", { name: /^Prompt cache/ }),
    ).not.toBeInTheDocument()

    await user.click(
      screen.getByRole("button", { name: "Back to the session" }),
    )
    expect(
      screen.getByRole("heading", { name: /^Prompt cache/ }),
    ).toBeInTheDocument()
    expect(screen.getByTestId("prompt-cache-call-readout")).toHaveTextContent(
      /^Call 42 ·/,
    )
    expect(
      screen.getByRole("button", { name: /^Call 42 · gpt-5/ }),
    ).toHaveFocus()
    expect(
      screen.queryByRole("button", { name: "Back to the session" }),
    ).not.toBeInTheDocument()
  })
})
