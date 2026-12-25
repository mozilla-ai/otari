import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { Section } from "@/design-system/layout/Section"

describe("Section", () => {
  it("names itself by its heading", () => {
    render(
      <Section aria-labelledby="details">
        <h2 id="details">Details</h2>
      </Section>,
    )
    expect(screen.getByRole("region", { name: "Details" })).toBeInTheDocument()
  })

  it("does not take a className, so a page cannot draw its own line", () => {
    // @ts-expect-error the lines and the air belong to the section
    render(<Section className="border-b">rows</Section>)
    expect(screen.getByText("rows")).toBeInTheDocument()
  })
})
