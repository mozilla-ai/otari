import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { hasFormattedForm, IOBlock } from "./IOBlock"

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

  it("draws a list that is not all messages as JSON", () => {
    const { container } = render(
      <IOBlock label="Output" value="[1, null]" format="formatted" />,
    )

    expect(container.querySelector("pre")?.textContent).toBe(
      "[\n  1,\n  null\n]",
    )
  })

  it("reads a record's message key only when that key is all it has", () => {
    render(
      <IOBlock
        label="Output"
        value={'{"message":"done","files":["a"]}'}
        format="formatted"
      />,
    )

    expect(screen.getByText(/"files"/).closest("pre")).toBeInTheDocument()
    expect(screen.getByText(/"done"/)).toBeInTheDocument()
  })

  it("keeps every field of a record that has content but no role", () => {
    render(
      <IOBlock
        label="Output"
        value={[{ content: "text", path: "a.txt" }]}
        format="formatted"
      />,
    )

    expect(screen.getByText(/"a\.txt"/)).toBeInTheDocument()
  })

  it("draws an object under message as JSON rather than as its text", () => {
    render(
      <IOBlock
        label="Output"
        value={'{"message":{"id":1}}'}
        format="formatted"
      />,
    )

    expect(screen.queryByText("[object Object]")).not.toBeInTheDocument()
    expect(screen.getByText(/"id"/).closest("pre")).toBeInTheDocument()
  })

  it.each([
    [[1, null], false],
    [[], false],
    [{ message: "done", files: ["a"] }, false],
    [{ message: "done" }, true],
    [{ message: "" }, false],
    [[{ role: "user", content: "hi" }], true],
    ['{"a":1}', true],
  ])("offers Formatted for %j: %s", (value, expected) => {
    expect(hasFormattedForm(value)).toBe(expected)
  })
})
