import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { toTrace } from "./fromApi"
import { TracePeek } from "./TracePeek"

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
          cache_write_tokens: 0,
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
          cache_write_tokens: 0,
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

    const cacheHeading = screen.getByRole("heading", {
      name: "Prompt cache by model call",
    })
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
      screen.queryByRole("heading", { name: "Prompt cache by model call" }),
    ).not.toBeInTheDocument()
  })
})
