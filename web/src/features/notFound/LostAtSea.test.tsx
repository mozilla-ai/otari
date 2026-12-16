import { act, render, screen } from "@testing-library/react"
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

  it("turns the face toward a mouse anywhere on the page, and away from touch", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }))
    render(<LostAtSea fish={0} />)
    const scene = screen.getByRole("img", { name: /404/ })
    vi.spyOn(scene, "getBoundingClientRect").mockReturnValue(
      DOMRect.fromRect({ x: 100, y: 100, width: 200, height: 100 }),
    )
    const point = (pointerType: string, clientX: number, clientY: number) =>
      act(async () => {
        window.dispatchEvent(
          Object.assign(new Event("pointermove"), {
            pointerType,
            clientX,
            clientY,
          }),
        )
        await new Promise(requestAnimationFrame)
      })

    // Far right of the scene and level with it: as far right as the face turns.
    await point("mouse", 1000, 150)
    expect(scene.style.getPropertyValue("--gaze")).toBe("translate(2px, 0px)")

    await point("touch", 1000, 150)
    expect(scene.style.getPropertyValue("--gaze")).toBe("")
  })
})
