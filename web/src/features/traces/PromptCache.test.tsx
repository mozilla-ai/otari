import { act, render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import type { TraceSpan } from "@/client"
import { traceSpan } from "@/tests/traceFixtures"

import { PromptCache } from "./PromptCacheView"

const base = Date.parse("2026-12-01T00:00:00Z")
const at = (seconds: number) => new Date(base + seconds * 1000).toISOString()

function llm(index: number, overrides: Partial<TraceSpan> = {}): TraceSpan {
  return traceSpan({
    span_id: `llm-${String(index).padStart(4, "0")}`,
    kind: "llm",
    name: "chat",
    model: "model-a",
    start_time: at(index),
    end_time: at(index + 1),
    input_tokens: 100,
    output_tokens: 10,
    cache_read_tokens: 40,
    cache_write_tokens: 10,
    ...overrides,
  })
}

describe("PromptCache", () => {
  it("is omitted when there are no model calls", () => {
    const { container } = render(
      <PromptCache
        spans={[traceSpan({ span_id: "tool", kind: "tool" })]}
        onSelect={vi.fn()}
      />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it("renders a legend, exact call readout, and opens an individual call", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = [
      llm(1, {
        span_id: "call-1",
        model: "opus",
        input_tokens: 100_000,
        cache_read_tokens: 90_000,
        cache_write_tokens: 5_000,
      }),
      llm(2, {
        span_id: "call-2",
        model: "sonnet",
        input_tokens: 10_000,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
      }),
    ]
    render(<PromptCache spans={spans} onSelect={onSelect} />)

    expect(
      screen.getByRole("heading", { name: "Prompt cache by model call" }),
    ).toBeInTheDocument()
    const legend = screen.getByRole("list", { name: "Cache token legend" })
    expect(within(legend).getByText("Fresh input")).toBeInTheDocument()
    expect(within(legend).getByText("Cache read")).toBeInTheDocument()
    expect(within(legend).getByText("Cache write")).toBeInTheDocument()

    const first = screen.getByRole("button", { name: /Call 1 · opus/ })
    const second = screen.getByRole("button", { name: /Call 2 · sonnet/ })
    expect(first).toHaveAccessibleName(
      /100,000 input tokens · 5,000 fresh input · 90,000 cache read \(90%\) · 5,000 cache write/,
    )
    expect(screen.getByTestId("prompt-cache-call-readout")).toHaveTextContent(
      "Call 1 · opus · 100,000 input tokens · 5,000 fresh input · 90,000 cache read (90%) · 5,000 cache write",
    )

    await user.click(second)
    expect(screen.getByTestId("prompt-cache-call-readout")).toHaveTextContent(
      "Call 2 · sonnet · 10,000 input tokens · 10,000 fresh input · 0 cache read (0%) · 0 cache write",
    )
    expect(onSelect).toHaveBeenCalledWith("call-2")
  })

  it("selects a group by keyboard, keeps it visible, and opens a call by keyboard", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = Array.from({ length: 1_000 }, (_, i) => llm(i + 1))
    render(<PromptCache spans={spans} onSelect={onSelect} />)

    const group = screen.getByRole("button", { name: /^Calls 401–420:/ })
    expect(group).toHaveAttribute("aria-pressed", "false")
    act(() => group.focus())
    await user.keyboard("{Enter}")

    expect(group).toHaveAttribute("aria-pressed", "true")
    expect(group).toBeVisible()
    expect(
      screen.getByRole("heading", { name: "Calls 401–420" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("20 of 20 calls reported a usable split"),
    ).toBeInTheDocument()

    const calls = screen.getByRole("group", { name: "Model calls" })
    expect(within(calls).getAllByRole("button")).toHaveLength(20)
    const call = screen.getByRole("button", { name: /^Call 401 · model-a/ })
    act(() => call.focus())
    await user.keyboard("{Enter}")
    expect(onSelect).toHaveBeenCalledWith("llm-0401")
  })

  it("shows weighted group share and lowest reuse on a group readout", async () => {
    const user = userEvent.setup()
    const spans = Array.from({ length: 101 }, (_, i) => llm(i + 1))
    spans[0] = llm(1, {
      input_tokens: 90_000,
      cache_read_tokens: 90_000,
      cache_write_tokens: 0,
    })
    spans[1] = llm(2, {
      input_tokens: 10_000,
      cache_read_tokens: 0,
      cache_write_tokens: 0,
    })
    spans[2] = llm(3, {
      input_tokens: 10_000,
      cache_read_tokens: 0,
      cache_write_tokens: 0,
    })
    render(<PromptCache spans={spans} onSelect={vi.fn()} />)

    await user.click(screen.getByRole("button", { name: /^Calls 1–3:/ }))

    expect(screen.getByText(/Total input 110,000 tokens/)).toBeInTheDocument()
    expect(screen.getByText(/82% read from cache/)).toBeInTheDocument()
    expect(
      screen.getByText("Lowest cache reuse: Call 2 (0%)"),
    ).toBeInTheDocument()
    expect(
      screen.getByText("3 of 3 calls reported a usable split"),
    ).toBeInTheDocument()
  })

  it("reports partial coverage, selects all-unavailable groups, and describes unavailable calls", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = Array.from({ length: 51 }, (_, i) => llm(i + 1))
    spans[1] = llm(2, { cache_read_tokens: null })
    spans[2] = llm(3, { input_tokens: 0 })
    spans[3] = llm(4, { cache_read_tokens: null, cache_write_tokens: null })
    render(<PromptCache spans={spans} onSelect={onSelect} />)

    await user.click(screen.getByRole("button", { name: /^Calls 1–2:/ }))
    expect(
      screen.getByText("1 of 2 calls reported a usable split"),
    ).toBeInTheDocument()

    const unavailableGroup = screen.getByRole("button", {
      name: /^Calls 3–4: no usable cache token breakdown/,
    })
    await user.click(unavailableGroup)
    expect(unavailableGroup).toHaveAttribute("aria-pressed", "true")
    expect(
      screen.getByText(/No usable cache token breakdown\. 2 calls loaded\./),
    ).toBeInTheDocument()

    const invalid = screen.getByRole("button", {
      name: "Call 3 · model-a · Invalid token split",
    })
    const missing = screen.getByRole("button", {
      name: "Call 4 · model-a · Not reported",
    })
    expect(screen.queryByText("0% read from cache")).not.toBeInTheDocument()
    await user.click(missing)
    expect(screen.getByTestId("prompt-cache-call-readout")).toHaveTextContent(
      "Call 4 · model-a · Not reported",
    )
    await user.click(invalid)
    expect(onSelect).toHaveBeenCalledWith("llm-0003")
  })

  it("labels a truncated trace and replaces the chart when no call has a usable split", () => {
    const { rerender } = render(
      <PromptCache spans={[llm(1)]} truncated onSelect={vi.fn()} />,
    )
    expect(screen.getByText("Partial trace")).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { name: "Prompt cache by model call" }),
    ).toBeInTheDocument()

    rerender(
      <PromptCache
        spans={[
          llm(1, { cache_read_tokens: null }),
          llm(2, { input_tokens: 0 }),
        ]}
        onSelect={vi.fn()}
      />,
    )
    expect(
      screen.getByText("No usable cache token breakdown"),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("list", { name: "Cache token legend" }),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /Call 1/ }),
    ).not.toBeInTheDocument()
  })
})
