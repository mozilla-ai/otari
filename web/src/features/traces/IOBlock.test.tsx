import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { IOBlock } from "./IOBlock"

// jsdom lays nothing out, so the class on the block that scrolls is the only
// reachable expression of "this JSON scrolls sideways and stops at its edge"
// rather than chaining a swipe into browser history.
describe("IOBlock", () => {
  it("keeps a horizontal swipe past a JSON block's edge inside it", () => {
    render(
      <IOBlock
        label="Input"
        value={{ arguments: { path: "/tmp/report.csv" } }}
        format="raw"
      />,
    )

    expect(screen.getByText(/"path"/).closest("pre")).toHaveClass(
      "overscroll-x-contain",
    )
  })

  it("keeps that swipe inside a message whose content is structured too", () => {
    render(
      <IOBlock
        label="Input"
        value={[{ role: "assistant", content: { parts: ["search"] } }]}
        format="formatted"
      />,
    )

    expect(screen.getByText(/"parts"/).closest("pre")).toHaveClass(
      "overscroll-x-contain",
    )
  })
})
