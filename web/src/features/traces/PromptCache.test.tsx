import { act, render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { describe, expect, it, vi } from "vitest"
import type { TraceSpan } from "@/client"
import { traceSpan } from "@/tests/traceFixtures"
import { PromptCache } from "./PromptCacheView"
import { buildPromptCache } from "./promptCache"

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
    cache_write_tokens: null,
    ...overrides,
  })
}

function Chart({
  spans,
  truncated = false,
  initialGroup = null,
  onSelect = () => {},
}: {
  spans: TraceSpan[]
  truncated?: boolean
  initialGroup?: number | null
  onSelect?: (spanId: string) => void
}) {
  const [openGroup, setOpenGroup] = useState(initialGroup)
  return (
    <PromptCache
      data={buildPromptCache(spans, { truncated })}
      openGroup={openGroup}
      onOpenGroup={setOpenGroup}
      onSelect={onSelect}
    />
  )
}

const readout = () => screen.getByTestId("prompt-cache-call-readout")

describe("PromptCache", () => {
  it("is omitted when there are no model calls", () => {
    const { container } = render(
      <Chart spans={[traceSpan({ span_id: "tool", kind: "tool" })]} />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it("splits reads only, opens the lowest-reuse call in the readout, and opens a call", async () => {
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
      }),
    ]
    render(<Chart spans={spans} onSelect={onSelect} />)

    expect(
      screen.getByRole("heading", { name: "Prompt cache by model call" }),
    ).toBeInTheDocument()
    const legend = screen.getByRole("list", { name: "Cache token legend" })
    expect(
      within(legend)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual(["From cache", "Not from cache"])
    expect(screen.queryByText(/cache write/i)).not.toBeInTheDocument()

    const first = screen.getByRole("button", { name: /^Call 1 · opus/ })
    expect(first).toHaveAccessibleName(
      "Call 1 · opus · 100,000 input tokens · 90,000 from cache (90%) · 10,000 not from cache",
    )
    expect(first).not.toHaveAttribute("title")
    expect(readout()).toHaveTextContent(
      "Call 2 · sonnet · 10,000 input tokens · 0 from cache (0%) · 10,000 not from cache",
    )
    expect(readout()).not.toHaveAttribute("aria-live")

    await user.hover(first)
    expect(readout()).toHaveTextContent(/^Call 1 · opus/)

    await user.click(screen.getByRole("button", { name: /^Call 2 · sonnet/ }))
    expect(onSelect).toHaveBeenCalledWith("call-2")
  })

  it("selects a group by keyboard, defaults to its lowest call, and opens a call by keyboard", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = Array.from({ length: 1_000 }, (_, i) => llm(i + 1))
    spans[406] = llm(407, { cache_read_tokens: 5 })
    render(<Chart spans={spans} onSelect={onSelect} />)

    const group = screen.getByRole("button", { name: /^Calls 401–420:/ })
    expect(group).toHaveAttribute("aria-pressed", "false")
    expect(group).not.toHaveAttribute("title")
    act(() => group.focus())
    await user.keyboard("{Enter}")

    expect(group).toHaveAttribute("aria-pressed", "true")
    expect(
      screen.getByRole("heading", { name: "Calls 401–420" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Lowest cache reuse: Call 407 (5%)"),
    ).toBeInTheDocument()
    expect(
      screen.getByText("20 of 20 calls reported a usable split"),
    ).toBeInTheDocument()
    expect(readout()).toHaveTextContent(/^Call 407 ·/)

    const calls = screen.getByRole("group", { name: "Model calls" })
    expect(within(calls).getAllByRole("button")).toHaveLength(20)
    const call = screen.getByRole("button", { name: /^Call 401 · model-a/ })
    act(() => call.focus())
    expect(readout()).toHaveTextContent(/^Call 401 ·/)
    await user.keyboard("{Enter}")
    expect(onSelect).toHaveBeenCalledWith("llm-0401")

    await user.click(group)
    expect(group).toHaveAttribute("aria-pressed", "false")
    expect(
      screen.queryByRole("group", { name: "Model calls" }),
    ).not.toBeInTheDocument()
  })

  it("opens on the group its parent holds", () => {
    const spans = Array.from({ length: 1_000 }, (_, i) => llm(i + 1))
    render(<Chart spans={spans} initialGroup={20} />)

    expect(
      screen.getByRole("button", { name: /^Calls 401–420:/ }),
    ).toHaveAttribute("aria-pressed", "true")
    expect(
      screen.getByRole("heading", { name: "Calls 401–420" }),
    ).toBeInTheDocument()
  })

  it("weights the group share by input and names the second call lowest", async () => {
    const user = userEvent.setup()
    const spans = Array.from({ length: 101 }, (_, i) => llm(i + 1))
    spans[0] = llm(1, { input_tokens: 90_000, cache_read_tokens: 90_000 })
    spans[1] = llm(2, { input_tokens: 10_000, cache_read_tokens: 0 })
    spans[2] = llm(3, { input_tokens: 10_000, cache_read_tokens: 0 })
    render(<Chart spans={spans} />)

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
    spans[3] = llm(4, { input_tokens: null })
    render(<Chart spans={spans} onSelect={onSelect} />)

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
    expect(readout()).toHaveTextContent(
      "Call 3 · model-a · Invalid token split",
    )

    const invalid = screen.getByRole("button", {
      name: "Call 3 · model-a · Invalid token split",
    })
    const missing = screen.getByRole("button", {
      name: "Call 4 · model-a · Not reported",
    })
    expect(screen.queryByText("0% read from cache")).not.toBeInTheDocument()
    act(() => missing.focus())
    expect(readout()).toHaveTextContent("Call 4 · model-a · Not reported")
    await user.click(invalid)
    expect(onSelect).toHaveBeenCalledWith("llm-0003")
  })

  it("labels a truncated trace and replaces the chart when no call has a usable split", () => {
    const { rerender } = render(<Chart spans={[llm(1)]} truncated />)
    expect(screen.getByText("Partial trace")).toBeInTheDocument()

    rerender(
      <Chart
        spans={[
          llm(1, { cache_read_tokens: null }),
          llm(2, { cache_read_tokens: 200 }),
        ]}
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
