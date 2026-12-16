import { act, fireEvent, render, screen } from "@testing-library/react"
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

    const face = scene.querySelector(".sea-lion-face") as SVGGElement

    // Far right of the scene and level with it: as far right as the face turns.
    await point("mouse", 1000, 150)
    expect(face.style.getPropertyValue("--gaze")).toBe("translate(2px, 0px)")

    await point("touch", 1000, 150)
    expect(face.style.getPropertyValue("--gaze")).toBe("")
  })

  it("counts a catch when its fish lands, and crowns the fourth", () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }))
    const { container, rerender } = render(<LostAtSea fish={0} />)
    const scene = screen.getByRole("img", { name: /404/ })
    const flights = () => container.querySelectorAll(".fish-arc")
    // jsdom has no AnimationEvent, so React listens for the WebKit-prefixed name.
    const land = (flight: Element) => {
      fireEvent.animationEnd(flight)
      fireEvent(flight, new Event("webkitAnimationEnd", { bubbles: true }))
    }

    for (const fish of [1, 2, 3, 4]) {
      rerender(<LostAtSea fish={fish} />)
      expect(flights()).toHaveLength(1)
      expect(scene).not.toHaveAccessibleName(/crowned/)
      land(flights()[0] as Element)
      expect(flights()).toHaveLength(0)
    }

    expect(scene).toHaveAccessibleName(/crowned/)
  })
})
