import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { Toaster } from "@/design-system/feedback/Toaster"
import {
  TOAST_EXIT_MS,
  type ToastInput,
  useToastQueue,
} from "@/design-system/feedback/useToastQueue"

/**
 * jsdom has no layout, so the stack is asserted on what positions it: each
 * item's `--toast-index` and data attributes, which the stylesheet turns into
 * the 14px peek, the narrowing and the fan-out.
 */
function Harness({ initial = [] }: { initial?: ToastInput[] }) {
  const queue = useToastQueue()
  return (
    <>
      <button type="button" onClick={() => initial.forEach(queue.show)}>
        Raise
      </button>
      <Toaster toasts={queue.toasts} onDismiss={queue.dismiss} />
    </>
  )
}

const THREE: ToastInput[] = [
  { title: "First" },
  { title: "Second" },
  { title: "Third", actionLabel: "Undo", onAction: () => {} },
]

function raise(toasts: ToastInput[]) {
  render(<Harness initial={toasts} />)
  fireEvent.click(screen.getByRole("button", { name: "Raise" }))
}

// Scoped to the list: the announcement repeats a toast's words.
const inList = () => within(screen.getByRole("list"))
const item = (title: string) =>
  inList().getByText(title).closest("li") as HTMLElement
const hover = (element: HTMLElement) =>
  fireEvent.pointerEnter(element, { pointerType: "mouse" })
const unhover = (element: HTMLElement) =>
  fireEvent.pointerLeave(element, { pointerType: "mouse" })

describe("Toaster", () => {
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

  it("is a labeled region only while it holds toasts", () => {
    const { rerender } = render(<Toaster toasts={[]} onDismiss={() => {}} />)
    expect(screen.queryByRole("region")).toBeNull()
    expect(screen.queryByRole("status")).toBeNull()
    rerender(
      <Toaster toasts={[{ id: "a", title: "Saved" }]} onDismiss={() => {}} />,
    )
    expect(
      screen.getByRole("region", { name: "Notifications" }),
    ).toBeInTheDocument()
  })

  it("announces each new toast once, through one region", () => {
    raise([{ title: "First", description: "ci-bot" }])
    advance(0)
    expect(screen.getByRole("status")).toHaveTextContent("First, ci-bot")
    // A second toast worded the same empties the region and fills it again,
    // so it is read rather than taken for the one already there.
    fireEvent.click(screen.getByRole("button", { name: "Raise" }))
    expect(screen.getByRole("status")).toHaveTextContent("")
    advance(0)
    expect(screen.getByRole("status")).toHaveTextContent("First, ci-bot")
    // One leaving does not make the one behind it speak again.
    fireEvent.click(
      screen.getAllByRole("button", { name: "Dismiss notification" })[0],
    )
    advance(TOAST_EXIT_MS)
    expect(screen.getByRole("status")).toHaveTextContent("First, ci-bot")
  })

  it("stays out of the inert a dialog puts on the page", () => {
    raise(THREE)
    expect(
      screen.getByRole("list").closest("[data-react-aria-top-layer]"),
    ).not.toBeNull()
  })

  it("keeps focus where a pointer left it when a toast is dismissed", () => {
    raise(THREE)
    const undo = screen.getByRole("button", { name: "Undo" })
    fireEvent.pointerDown(undo, { pointerType: "mouse" })
    act(() => undo.focus())
    fireEvent.click(undo)
    const next = item("Second").querySelector(".otari-toast-close")
    expect(document.activeElement).not.toBe(next)
  })

  it("puts the newest in front and the older ones behind it, in order", () => {
    raise(THREE)
    const items = screen.getAllByRole("listitem")
    // Newest first in the DOM, so the front toast is the first tab stop.
    expect(items.map((li) => li.textContent)).toEqual([
      expect.stringContaining("Third"),
      expect.stringContaining("Second"),
      expect.stringContaining("First"),
    ])
    expect(item("Third")).toHaveAttribute("data-front")
    expect(item("Third").style.getPropertyValue("--toast-index")).toBe("0")
    expect(item("Second").style.getPropertyValue("--toast-index")).toBe("1")
    expect(item("First").style.getPropertyValue("--toast-index")).toBe("2")
    // The front one paints over the rest.
    expect(Number(item("Third").style.zIndex)).toBeGreaterThan(
      Number(item("Second").style.zIndex),
    )
  })

  it("lets only the front toast take input while collapsed", () => {
    raise(THREE)
    expect(item("Third")).not.toHaveAttribute("inert")
    expect(item("Second")).toHaveAttribute("inert")
    expect(item("First")).toHaveAttribute("inert")
  })

  it("fans out and pauses every countdown while hovered", () => {
    raise([
      { title: "First", durationMs: 1000 },
      { title: "Second", durationMs: 1000 },
    ])
    const list = screen.getByRole("list")
    hover(list)
    expect(list).toHaveAttribute("data-expanded")
    expect(item("Second")).not.toHaveAttribute("inert")
    advance(5000)
    expect(screen.getAllByRole("listitem")).toHaveLength(2)

    unhover(list)
    expect(list).not.toHaveAttribute("data-expanded")
    advance(1000 + TOAST_EXIT_MS)
    expect(screen.queryAllByRole("listitem")).toHaveLength(0)
  })

  it("shows three and holds the rest, hidden and paused, until room opens", () => {
    raise([
      { title: "One", durationMs: 1000 },
      { title: "Two", durationMs: 0 },
      { title: "Three", durationMs: 0 },
      { title: "Four", durationMs: 0 },
    ])
    expect(item("One")).toHaveAttribute("data-hidden")
    expect(item("One")).toHaveAttribute("inert")
    // Held: its second would otherwise have run out behind the other three.
    advance(5000)
    expect(inList().getByText("One")).toBeInTheDocument()

    fireEvent.click(
      screen.getAllByRole("button", { name: "Dismiss notification" })[0],
    )
    advance(TOAST_EXIT_MS)
    expect(item("One")).not.toHaveAttribute("data-hidden")
    advance(1000 + TOAST_EXIT_MS)
    expect(inList().queryByText("One")).toBeNull()
  })

  it("plays the exit before letting a dismissed toast go", () => {
    raise(THREE)
    fireEvent.click(
      screen.getAllByRole("button", { name: "Dismiss notification" })[0],
    )
    expect(item("Third")).toHaveAttribute("data-leaving")
    expect(item("Third")).toHaveAttribute("inert")
    // The rest close up at once rather than waiting for the exit.
    expect(item("Second")).toHaveAttribute("data-front")
    expect(item("Second").style.getPropertyValue("--toast-index")).toBe("0")
    advance(TOAST_EXIT_MS)
    expect(inList().queryByText("Third")).toBeNull()
  })

  it("dismisses the toast that has focus on Escape", () => {
    raise(THREE)
    fireEvent.keyDown(screen.getByRole("button", { name: "Undo" }), {
      key: "Escape",
    })
    expect(item("Third")).toHaveAttribute("data-leaving")
    expect(item("Second")).not.toHaveAttribute("data-leaving")
  })

  it("dismisses each toast on its own timer", () => {
    raise([
      { title: "Short", durationMs: 1000 },
      { title: "Long", durationMs: 4000 },
    ])
    advance(1000 + TOAST_EXIT_MS)
    expect(inList().queryByText("Short")).toBeNull()
    expect(inList().getByText("Long")).toBeInTheDocument()
    // Long's 4000 end this much later.
    advance(4000 - (1000 + TOAST_EXIT_MS) - 1)
    expect(item("Long")).not.toHaveAttribute("data-leaving")
    advance(1)
    expect(item("Long")).toHaveAttribute("data-leaving")
  })
  it("hands focus to the next front toast when the focused one is dismissed", () => {
    raise(THREE)
    const undo = screen.getByRole("button", { name: "Undo" })
    act(() => undo.focus())
    fireEvent.keyDown(undo, { key: "Escape" })
    const next = item("Second").querySelector(".otari-toast-close")
    expect(document.activeElement).toBe(next)
  })

  it("does not stay paused after its last toast leaves from under the pointer", () => {
    raise([{ title: "Only", durationMs: 1000 }])
    const list = screen.getByRole("list")
    hover(list)
    fireEvent.click(
      screen.getByRole("button", { name: "Dismiss notification" }),
    )
    advance(TOAST_EXIT_MS)
    expect(list).not.toHaveAttribute("data-expanded")

    // No leave ever arrived, and the next toast still runs out on time.
    fireEvent.click(screen.getByRole("button", { name: "Raise" }))
    advance(1000 + TOAST_EXIT_MS)
    expect(inList().queryByText("Only")).toBeNull()
  })
})
