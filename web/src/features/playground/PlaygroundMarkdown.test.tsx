import { render } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { PlaygroundMarkdown } from "./PlaygroundMarkdown"

// KaTeX scrolls a formula by wrapping it in a container of its own, so the
// containment is a selector in the wrapper's class list rather than a class on
// an element this test could query. jsdom runs no cascade, so that class list is
// the whole of what "a formula stops at its edge instead of chaining a swipe
// into browser history" can be pinned by here.
describe("PlaygroundMarkdown", () => {
  it("stops a formula's own horizontal scroll at its edge", () => {
    const { container } = render(
      <PlaygroundMarkdown>{"$$\na+b\n$$\n\ninline $c$\n"}</PlaygroundMarkdown>,
    )

    const wrapper = container.firstElementChild as HTMLElement
    // Display math and the inline KaTeX that can still outgrow a line.
    expect(wrapper).toHaveClass("[&_.katex-display]:overscroll-x-contain")
    expect(wrapper).toHaveClass(
      "[&_:not(.katex-display)>.katex]:overscroll-x-contain",
    )
  })
})
