import { screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { renderWithRouter } from "@/tests/router"
import { ViewTabs } from "./ViewTabs"

describe("ViewTabs", () => {
  it("keeps a horizontal swipe past the row's edge inside it", async () => {
    await renderWithRouter(
      <ViewTabs
        label="Session views"
        current="/sessions"
        tabs={[{ to: "/sessions", label: "All" }]}
      />,
    )

    // jsdom lays nothing out, so the class on the row is the only reachable
    // expression of "a row too wide for a phone scrolls sideways and stops at
    // its edge" rather than chaining a swipe into browser history.
    expect(
      screen.getByRole("navigation", { name: "Session views" })
        .firstElementChild,
    ).toHaveClass("overscroll-x-contain")
  })
})
