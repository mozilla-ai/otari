import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { MiddleTruncate, splitForMiddleTruncate } from "./MiddleTruncate"

describe("splitForMiddleTruncate", () => {
  it("keeps a file's extension and the end of its stem", () => {
    expect(
      splitForMiddleTruncate("very-long-report-name-final-v3.pdf", "file"),
    ).toEqual({ head: "very-long-report-name-", tail: "final-v3.pdf" })
  })

  it("keeps a compound extension whole", () => {
    expect(
      splitForMiddleTruncate("backup-of-the-database-2024.tar.gz", "file").tail,
    ).toBe("ase-2024.tar.gz")
  })

  it("treats a file with no extension like an id", () => {
    expect(
      splitForMiddleTruncate("a-very-long-file-name-without-dots", "file").tail,
    ).toBe("without-dots")
  })

  it("starts an id's tail just after a boundary", () => {
    expect(
      splitForMiddleTruncate("anthropic:claude-3-5-sonnet-20241022").tail,
    ).toBe("20241022")
    expect(splitForMiddleTruncate("openai:gpt-4o-mini-2024-07-18").tail).toBe(
      "2024-07-18",
    )
  })

  it("cuts a boundaryless id at a fixed width", () => {
    const { head, tail } = splitForMiddleTruncate("abcdefghijklmnopqrstuvwxyz")
    expect(head + tail).toBe("abcdefghijklmnopqrstuvwxyz")
    expect(tail).toHaveLength(12)
  })

  it("does not split text that fits", () => {
    expect(splitForMiddleTruncate("gpt-4o-mini")).toEqual({
      head: "gpt-4o-mini",
      tail: "",
    })
    expect(splitForMiddleTruncate("a.pdf", "file")).toEqual({
      head: "a.pdf",
      tail: "",
    })
  })
})

describe("MiddleTruncate", () => {
  const NAME = "very-long-report-name-final-v3.pdf"

  it("puts the full text on the title and reads it once", () => {
    render(<MiddleTruncate text={NAME} kind="file" />)
    expect(screen.getByTitle(NAME)).toBeInTheDocument()
    expect(screen.getAllByText(NAME)).toHaveLength(1)
  })

  it("gives way at the head first and keeps the tail a last resort", () => {
    render(<MiddleTruncate text={NAME} kind="file" />)
    const head = screen.getByText("very-long-report-name-")
    const tail = screen.getByText("final-v3.pdf")
    expect(head).toHaveClass("min-w-[3ch]", "text-ellipsis")
    expect(tail).toHaveClass("min-w-0", "shrink-[0.0001]")
    expect(tail).toHaveAttribute("aria-hidden", "true")
  })

  it("renders short text whole", () => {
    render(<MiddleTruncate text="gpt-4o" />)
    expect(screen.getAllByText("gpt-4o")).toHaveLength(1)
  })
})
