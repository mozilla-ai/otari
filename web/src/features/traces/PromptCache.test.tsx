import { act, render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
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
  initialCall = null,
  onSelect = () => {},
}: {
  spans: TraceSpan[]
  truncated?: boolean
  initialCall?: string | null
  onSelect?: (spanId: string) => void
}) {
  const [callId, setCallId] = useState(initialCall)
  return (
    <PromptCache
      data={buildPromptCache(spans, { truncated })}
      callId={callId}
      onCallChange={setCallId}
      onSelect={onSelect}
    />
  )
}

const readout = () => screen.getByTestId("prompt-cache-call-readout")
const bars = () =>
  within(screen.getByRole("group", { name: "Model calls" })).getAllByRole(
    "button",
  )

/** jsdom has no layout: 22px per bar in a strip 440px wide. */
function layOutStrip() {
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(18)
  vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(440)
  vi.spyOn(HTMLElement.prototype, "offsetLeft", "get").mockImplementation(
    function (this: HTMLElement) {
      return (Number(this.dataset.spanId?.slice(4) ?? 1) - 1) * 22
    },
  )
}
const strip = () => screen.getByRole("group", { name: "Model calls" })

describe("PromptCache", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it("scrolls for the outlier and key moves, but not for focus from a press", async () => {
    const user = userEvent.setup()
    layOutStrip()
    const spans = Array.from({ length: 200 }, (_, i) =>
      llm(i + 1, { cache_read_tokens: i === 99 ? 0 : 95 }),
    )
    render(<Chart spans={spans} />)
    const outlierLeft = 99 * 22 - (440 - 18) / 2
    expect(strip().scrollLeft).toBe(outlierLeft)

    strip().scrollLeft = 0
    await user.click(screen.getByRole("button", { name: "Call 100 (0%)" }))
    expect(strip().scrollLeft).toBe(outlierLeft)

    strip().scrollLeft = 10
    await user.pointer({
      keys: "[MouseLeft>]",
      target: screen.getByRole("button", { name: /^Call 1 ·/ }),
    })
    expect(screen.getByRole("button", { name: /^Call 1 ·/ })).toHaveFocus()
    expect(strip().scrollLeft).toBe(10)
    await user.pointer({ keys: "[/MouseLeft]" })

    await user.keyboard("{End}")
    expect(strip().scrollLeft).toBe(199 * 22 - (440 - 18) / 2)
  })

  it("scrolls to the outlier once a strip mounted hidden is shown", () => {
    layOutStrip()
    const clientWidth = vi
      .spyOn(Element.prototype, "clientWidth", "get")
      .mockReturnValue(0)
    let resize: (width: number) => void = () => {}
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(private readonly callback: ResizeObserverCallback) {}
        observe(target: Element) {
          resize = (width) =>
            act(() =>
              this.callback(
                [{ target, contentRect: { width } } as ResizeObserverEntry],
                this as unknown as ResizeObserver,
              ),
            )
        }
        unobserve() {}
        disconnect() {}
      },
    )
    const spans = Array.from({ length: 200 }, (_, i) =>
      llm(i + 1, { cache_read_tokens: i === 99 ? 0 : 95 }),
    )
    render(<Chart spans={spans} />)
    expect(strip().scrollLeft).toBe(0)

    clientWidth.mockReturnValue(440)
    resize(440)
    expect(strip().scrollLeft).toBe(99 * 22 - (440 - 18) / 2)
  })

  it("marks only the chosen call, on its label", () => {
    render(<Chart spans={[llm(1), llm(2)]} />)
    const [first, second] = bars()
    expect(within(first).getByText("1")).toHaveClass("font-semibold")
    expect(within(second).getByText("2")).not.toHaveClass("font-semibold")
  })

  it("lets keys it does not handle reach the document", async () => {
    const user = userEvent.setup()
    const seen: string[] = []
    const listen = (event: KeyboardEvent) => seen.push(event.key)
    document.addEventListener("keydown", listen)
    try {
      render(<Chart spans={[llm(1), llm(2)]} />)
      act(() => bars()[0].focus())
      await user.keyboard("{Escape}jk{ArrowRight}")
      expect(seen).toEqual(["Escape", "j", "k"])
    } finally {
      document.removeEventListener("keydown", listen)
    }
  })

  it("titles the band with its call count and the model they went to", () => {
    const { rerender } = render(<Chart spans={[llm(1), llm(2)]} />)
    expect(
      screen.getByRole("heading", { name: "Prompt cache" }),
    ).toBeInTheDocument()
    expect(screen.getByText("2 calls to model-a")).toBeInTheDocument()

    rerender(
      <Chart
        spans={[llm(1), llm(2, { model: "model-b" }), llm(3, { model: null })]}
      />,
    )
    expect(screen.getByText("3 calls to 2 models")).toBeInTheDocument()
  })

  it("is omitted when there are no model calls", () => {
    const { container } = render(
      <Chart spans={[traceSpan({ span_id: "tool", kind: "tool" })]} />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it("splits reads only, starts the readout on the first call when none stands out, and opens a call", async () => {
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
    expect(screen.queryByText(/Lowest cache reuse/)).not.toBeInTheDocument()
    expect(readout()).toHaveTextContent(/^Call 1 · opus/)
    expect(readout()).not.toHaveAttribute("aria-live")

    const second = screen.getByRole("button", { name: /^Call 2 · sonnet/ })
    expect(second).toHaveAccessibleName(
      "Call 2 · sonnet · 10,000 input tokens · 0 from cache (0%) · 10,000 not from cache",
    )
    await user.hover(second)
    expect(readout()).toHaveTextContent(/^Call 2 · sonnet/)
    await user.unhover(second)
    expect(readout()).toHaveTextContent(/^Call 1 · opus/)

    await user.click(screen.getByRole("button", { name: /^Call 2 · sonnet/ }))
    expect(onSelect).toHaveBeenCalledWith("call-2")
  })

  it("names the outlier above the strip, as a jump to it", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = [
      llm(1, { cache_read_tokens: 0 }),
      llm(2, { cache_read_tokens: 95 }),
      llm(3, { cache_read_tokens: 95 }),
      llm(4, { cache_read_tokens: 0 }),
    ]
    render(<Chart spans={spans} initialCall="llm-0001" onSelect={onSelect} />)

    expect(screen.getByText(/^Lowest cache reuse:/)).toBeInTheDocument()
    expect(screen.queryByText(/read from cache/)).not.toBeInTheDocument()
    expect(screen.queryByText(/usable split/)).not.toBeInTheDocument()
    expect(readout()).toHaveTextContent(/^Call 1 ·/)

    await user.click(screen.getByRole("button", { name: "Call 4 (0%)" }))
    expect(readout()).toHaveTextContent(/^Call 4 ·/)
    expect(
      screen.getByRole("button", { name: /^Call 4 · model-a/ }),
    ).toHaveFocus()
    expect(onSelect).not.toHaveBeenCalled()
  })

  it("keeps one tab stop and moves between calls with arrow, Home and End keys", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = Array.from({ length: 1_000 }, (_, i) => llm(i + 1))
    spans[406] = llm(407, { cache_read_tokens: 5 })
    render(<Chart spans={spans} onSelect={onSelect} />)

    expect(bars()).toHaveLength(1_000)
    const tabbable = bars().filter((bar) => bar.tabIndex === 0)
    expect(tabbable.map((bar) => bar.getAttribute("aria-label"))).toEqual([
      expect.stringMatching(/^Call 407 ·/),
    ])

    act(() => tabbable[0].focus())
    await user.keyboard("{ArrowRight}")
    expect(screen.getByRole("button", { name: /^Call 408 ·/ })).toHaveFocus()
    expect(readout()).toHaveTextContent(/^Call 408 ·/)
    await user.keyboard("{ArrowLeft}{ArrowLeft}")
    expect(screen.getByRole("button", { name: /^Call 406 ·/ })).toHaveFocus()
    await user.keyboard("{End}")
    expect(screen.getByRole("button", { name: /^Call 1000 ·/ })).toHaveFocus()
    await user.keyboard("{Home}")
    expect(screen.getByRole("button", { name: /^Call 1 ·/ })).toHaveFocus()
    expect(bars().filter((bar) => bar.tabIndex === 0)).toHaveLength(1)

    await user.keyboard("{Enter}")
    expect(onSelect).toHaveBeenCalledWith("llm-0001")
  })

  it("restores the call its parent remembers", () => {
    const spans = Array.from({ length: 60 }, (_, i) => llm(i + 1))
    render(<Chart spans={spans} initialCall="llm-0042" />)

    expect(readout()).toHaveTextContent(/^Call 42 ·/)
    expect(screen.getByRole("button", { name: /^Call 42 ·/ })).toHaveAttribute(
      "tabindex",
      "0",
    )
  })

  it("reports partial coverage and describes unusable calls", async () => {
    const user = userEvent.setup()
    const onSelect = vi.fn()
    const spans = [
      llm(1),
      llm(2, { cache_read_tokens: null }),
      llm(3, { input_tokens: 0 }),
      llm(4, { input_tokens: null }),
    ]
    render(<Chart spans={spans} onSelect={onSelect} />)

    const legend = screen.getByRole("list", { name: "Cache token legend" })
    expect(
      within(legend)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual([
      "From cache",
      "Not from cache",
      "No cache data (failed or not reported)",
    ])
    const invalid = screen.getByRole("button", {
      name: "Call 3 · model-a · Invalid token split",
    })
    const missing = screen.getByRole("button", {
      name: "Call 2 · model-a · Not reported",
    })
    act(() => missing.focus())
    expect(readout()).toHaveTextContent("Call 2 · model-a · Not reported")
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
