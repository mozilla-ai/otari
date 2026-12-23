import { render } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"

/**
 * `minHeightClass` replaces the padding rather than joining it: two padding
 * utilities on one element resolve by stylesheet order, not by the call site.
 */
describe("EmptyMessage", () => {
  function band(container: HTMLElement): HTMLElement {
    return container.firstElementChild as HTMLElement
  }

  it("pads itself when it is not holding a height", () => {
    const { container } = render(<EmptyMessage>Nothing here.</EmptyMessage>)

    expect(band(container)).toHaveClass("py-(--air)")
    expect(band(container).className).not.toContain("min-h-")
  })

  it("drops the padding when it holds a height, rather than fighting it", () => {
    const { container } = render(
      <EmptyMessage minHeightClass="min-h-[16rem]">No data.</EmptyMessage>,
    )

    expect(band(container)).toHaveClass("min-h-[16rem]")
    expect(band(container).className).not.toContain("py-")
  })

  it("renders what it is given", () => {
    const { getByText } = render(<EmptyMessage>No requests yet.</EmptyMessage>)

    expect(getByText("No requests yet.")).toBeInTheDocument()
  })
})
