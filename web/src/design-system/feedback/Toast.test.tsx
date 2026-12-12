import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { Toast } from "@/design-system/feedback/Toast"

/**
 * Hover and focus are fired as the native events the component listens for:
 * react-aria's hover never fires under jsdom, which is why the pause is wired
 * to `onMouseEnter`/`onFocus` rather than to a react-aria hook.
 */
describe("Toast", () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  const advance = (ms: number) =>
    act(() => {
      vi.advanceTimersByTime(ms)
    })

  it("renders the title alone when there is no description", () => {
    render(<Toast title="Key revoked" onDismiss={() => {}} />)
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent("Key revoked")
    expect(status.querySelectorAll("p")).toHaveLength(1)
  })

  it("renders the description under the title, on the subtle caption", () => {
    render(
      <Toast
        title="Event created"
        description="Sunday · December 3 at 9:00 AM"
        onDismiss={() => {}}
      />,
    )
    const line = screen.getByText("Sunday · December 3 at 9:00 AM")
    expect(line).toHaveClass("text-caption", "text-subtle")
  })

  it("announces its words politely, and only its words", () => {
    render(
      <Toast
        title="Event created"
        actionLabel="Undo"
        onAction={() => {}}
        onDismiss={() => {}}
      />,
    )
    const status = screen.getByRole("status")
    expect(status).toHaveAttribute("aria-live", "polite")
    expect(status).toHaveAttribute("aria-atomic", "true")
    // The controls sit outside the live region, so "Undo, Dismiss" is not read
    // out as part of the message.
    expect(status).not.toHaveTextContent("Undo")
  })

  it("draws no action without both a label and a handler", () => {
    render(<Toast title="Saved" actionLabel="Undo" onDismiss={() => {}} />)
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull()
  })

  it("runs the action and then dismisses", () => {
    const calls: string[] = []
    render(
      <Toast
        title="Event created"
        actionLabel="Undo"
        onAction={() => calls.push("action")}
        onDismiss={() => calls.push("dismiss")}
      />,
    )
    fireEvent.click(screen.getByRole("button", { name: "Undo" }))
    expect(calls).toEqual(["action", "dismiss"])
  })

  it("dismisses from the close button", () => {
    const onDismiss = vi.fn()
    render(<Toast title="Saved" onDismiss={onDismiss} />)
    fireEvent.click(
      screen.getByRole("button", { name: "Dismiss notification" }),
    )
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("dismisses on Escape from inside it", () => {
    const onDismiss = vi.fn()
    render(<Toast title="Saved" onDismiss={onDismiss} />)
    fireEvent.keyDown(
      screen.getByRole("button", { name: "Dismiss notification" }),
      { key: "Escape" },
    )
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("dismisses itself after its duration", () => {
    const onDismiss = vi.fn()
    render(<Toast title="Saved" durationMs={3000} onDismiss={onDismiss} />)
    advance(2999)
    expect(onDismiss).not.toHaveBeenCalled()
    advance(1)
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("defaults to five seconds", () => {
    const onDismiss = vi.fn()
    render(<Toast title="Saved" onDismiss={onDismiss} />)
    advance(4999)
    expect(onDismiss).not.toHaveBeenCalled()
    advance(1)
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("holds the countdown while hovered and resumes with what was left", () => {
    const onDismiss = vi.fn()
    const { container } = render(
      <Toast title="Saved" durationMs={3000} onDismiss={onDismiss} />,
    )
    const root = container.firstElementChild as HTMLElement
    advance(2000)
    fireEvent.mouseEnter(root)
    expect(root).toHaveAttribute("data-paused")
    advance(10_000)
    expect(onDismiss).not.toHaveBeenCalled()

    fireEvent.mouseLeave(root)
    expect(root).not.toHaveAttribute("data-paused")
    // 1000ms were left when the pointer arrived, not a fresh 3000.
    advance(999)
    expect(onDismiss).not.toHaveBeenCalled()
    advance(1)
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("holds the countdown while focus is inside it", () => {
    const onDismiss = vi.fn()
    const { container } = render(
      <Toast title="Saved" durationMs={1000} onDismiss={onDismiss} />,
    )
    const close = screen.getByRole("button", { name: "Dismiss notification" })
    fireEvent.focus(close)
    expect(container.firstElementChild).toHaveAttribute("data-paused")
    advance(5000)
    expect(onDismiss).not.toHaveBeenCalled()

    fireEvent.blur(close, { relatedTarget: document.body })
    advance(1000)
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("holds the countdown while its caller pauses it", () => {
    const onDismiss = vi.fn()
    const { container, rerender } = render(
      <Toast title="Saved" durationMs={1000} isPaused onDismiss={onDismiss} />,
    )
    expect(container.firstElementChild).toHaveAttribute("data-paused")
    advance(5000)
    expect(onDismiss).not.toHaveBeenCalled()
    rerender(<Toast title="Saved" durationMs={1000} onDismiss={onDismiss} />)
    advance(1000)
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it("draws the ring over its duration", () => {
    const { container } = render(
      <Toast title="Saved" durationMs={8000} onDismiss={() => {}} />,
    )
    expect(screen.getByTestId("toast-timer")).toBeInTheDocument()
    // The ring's animation reads this; the JS countdown reads the prop.
    expect(
      (container.firstElementChild as HTMLElement).style.getPropertyValue(
        "--toast-duration",
      ),
    ).toBe("8000ms")
  })

  it("stays up, with no ring, at a duration of zero", () => {
    const onDismiss = vi.fn()
    render(<Toast title="Saved" durationMs={0} onDismiss={onDismiss} />)
    expect(screen.queryByTestId("toast-timer")).toBeNull()
    advance(60_000)
    expect(onDismiss).not.toHaveBeenCalled()
  })
})
