import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { ApiError } from "@/shared/api/client"
import { ImportErrorNotice } from "./ImportErrorNotice"

const REJECTED = new ApiError(400, "x", "import_source_key_rejected")

describe("ImportErrorNotice", () => {
  it("says nothing without an error", () => {
    const { container } = render(<ImportErrorNotice error={undefined} />)
    expect(container).toBeEmptyDOMElement()
  })

  it("sets the title in the danger ink and what to do in the body's", () => {
    render(<ImportErrorNotice error={REJECTED} />)
    expect(screen.getByRole("alert")).toHaveClass("text-danger")
    expect(
      screen.getByText("OpenRouter didn't recognize this key."),
    ).toHaveClass("text-emphasis")
    expect(screen.getByText(/^Check that you copied all of it/)).toHaveClass(
      "text-foreground",
    )
  })
})
