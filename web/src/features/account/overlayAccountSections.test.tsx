import { render } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { AccountSections } from "@/features/account/overlayAccountSections"

describe("AccountSections", () => {
  it("renders nothing in this build", () => {
    const { container } = render(<AccountSections />)

    expect(container).toBeEmptyDOMElement()
  })
})
