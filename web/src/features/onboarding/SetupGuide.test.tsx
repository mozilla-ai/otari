import { render } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { SetupGuide } from "@/features/onboarding/SetupGuide"

describe("the base first-request guide seam", () => {
  it.each([true, false])(
    "renders nothing, whether or not the caller could serve a request (%s)",
    (canServeRequests) => {
      const { container } = render(
        <SetupGuide canServeRequests={canServeRequests} />,
      )

      expect(container).toBeEmptyDOMElement()
    },
  )
})
