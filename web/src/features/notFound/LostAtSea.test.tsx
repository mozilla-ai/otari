import { render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { LostAtSea } from "./LostAtSea"

describe("LostAtSea", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("shows the fourth catch without waiting for motion when motion is reduced", () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(prefers-reduced-motion: reduce)",
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }))
    const { rerender } = render(<LostAtSea fish={3} />)
    const scene = screen.getByRole("img", { name: /404/ })
    expect(scene).not.toHaveAccessibleName(/crowned/)
    rerender(<LostAtSea fish={4} />)
    expect(scene).toHaveAccessibleName(/crowned/)
    rerender(<LostAtSea fish={5} />)
    expect(scene).not.toHaveAccessibleName(/crowned/)
  })
})
