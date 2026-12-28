import { render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { logoTile, McpServerLogo } from "@/features/tools/McpServerLogo"
import type { RequestPolicy } from "@/shared/api/requestPolicy"

// Mutable so a case can stand in for a build that reaches the API on another origin.
const policy = vi.hoisted(
  (): RequestPolicy => ({ origin: "", credentials: "same-origin" }),
)
vi.mock("@/shared/api/overlayRequestPolicy", () => ({
  prepareRequests: async () => {},
  requestPolicy: () => policy,
}))

afterEach(() => {
  policy.origin = ""
  policy.credentials = "same-origin"
})

describe("logoTile", () => {
  it("tiles a logo only on the theme where it would vanish, on the other theme's surface", () => {
    expect(logoTile("dark", "dark")).toEqual({ tiled: true, surface: "light" })
    expect(logoTile("dark", "light")).toEqual({ tiled: false })
    expect(logoTile("light", "light")).toEqual({ tiled: true, surface: "dark" })
    expect(logoTile("light", "dark")).toEqual({ tiled: false })
    expect(logoTile("tile", "light")).toEqual({
      tiled: true,
      surface: undefined,
    })
    expect(logoTile(null, "dark")).toEqual({ tiled: false })
  })
})

describe("McpServerLogo", () => {
  it("draws the gateway's image, and the first letter when there is none", () => {
    const { container, rerender } = render(
      <McpServerLogo
        name="sentry"
        logoUrl="/api/v1/logo?v=1"
        tone="dark"
        theme="dark"
      />,
    )
    const image = container.querySelector("img")
    expect(image?.getAttribute("src")).toBe("/api/v1/logo?v=1")
    expect(image?.hasAttribute("crossorigin")).toBe(false)
    expect(container.querySelector("[data-theme='light']")).not.toBeNull()

    rerender(<McpServerLogo name="sentry" logoUrl={null} />)
    expect(screen.getByText("S")).toBeInTheDocument()
  })

  it("loads the gateway's image from the API's origin, with the session cookie, when that is not the page's", () => {
    policy.origin = "https://api.example.com"
    policy.credentials = "include"
    const { container, rerender } = render(
      <McpServerLogo name="sentry" logoUrl="/api/v1/logo?v=1" />,
    )
    const image = container.querySelector("img")
    expect(image?.getAttribute("src")).toBe(
      "https://api.example.com/api/v1/logo?v=1",
    )
    expect(image?.getAttribute("crossorigin")).toBe("use-credentials")

    // An upload's preview is the browser's own object URL, already loadable here.
    rerender(
      <McpServerLogo name="sentry" logoUrl="blob:https://app.example.com/1" />,
    )
    const preview = container.querySelector("img")
    expect(preview?.getAttribute("src")).toBe("blob:https://app.example.com/1")
    expect(preview?.hasAttribute("crossorigin")).toBe(false)
  })
})
