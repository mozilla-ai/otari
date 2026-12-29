import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { RefreshButton } from "@/design-system/actions/RefreshButton"

describe("RefreshButton", () => {
  it("fires onRefresh and shows a freshness label", async () => {
    const user = userEvent.setup()
    const onRefresh = vi.fn()
    render(
      <RefreshButton onRefresh={onRefresh} updatedAt={Date.now() - 5_000} />,
    )
    expect(screen.getByText(/Updated/)).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Refresh" }))
    expect(onRefresh).toHaveBeenCalledOnce()
  })

  it("hides the timestamp before the first load and disables while fetching", () => {
    const onRefresh = vi.fn()
    render(<RefreshButton onRefresh={onRefresh} isFetching updatedAt={0} />)
    expect(screen.queryByText(/Updated/)).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Refresh" })).toBeDisabled()
  })

  // Room for the label before it has anything to say, so the row it sits in
  // does not move when the first load lands. Only where a caller tracks
  // freshness at all: without `updatedAt` there is no label to make room for.
  it("holds the label's room before the first load, only where it has one", () => {
    const held = render(<RefreshButton onRefresh={vi.fn()} updatedAt={0} />)
    expect(held.container.querySelector(".invisible")).toBeInTheDocument()
    held.unmount()
    const none = render(<RefreshButton onRefresh={vi.fn()} />)
    expect(none.container.querySelector(".invisible")).not.toBeInTheDocument()
  })

  // jsdom has no layout, so the sizing classes are what is pinned.
  it("keeps a 44px target on a phone and the toolbar's density on a pointer", () => {
    render(<RefreshButton onRefresh={vi.fn()} updatedAt={Date.now()} />)
    const button = screen.getByRole("button", { name: "Refresh" })
    expect(button).toHaveClass("min-h-11", "min-w-11")
    expect(button).toHaveClass("md:min-h-8", "md:min-w-8")
  })
})
