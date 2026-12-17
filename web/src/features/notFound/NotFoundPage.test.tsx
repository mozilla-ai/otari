import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"

import { renderWithRouter } from "@/tests/router"
import { NotFoundPage } from "./NotFoundPage"

describe("NotFoundPage", () => {
  it("offers a keyboard route home from the missing path", async () => {
    const user = userEvent.setup()
    await renderWithRouter(<NotFoundPage path="/gone" />, {
      url: "/gone",
      routes: [{ path: "/", element: <h1>Activity</h1> }],
    })

    expect(screen.getByText("/gone")).toBeVisible()
    await user.tab()
    expect(
      screen.getByRole("link", { name: "Back to dashboard" }),
    ).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(
      await screen.findByRole("heading", { name: "Activity" }),
    ).toBeVisible()
  })

  it("announces repeat tosses without moving focus", async () => {
    const user = userEvent.setup()
    await renderWithRouter(<NotFoundPage path="/gone" />, { url: "/gone" })
    const toss = screen.getByRole("button", { name: "Toss a fish" })
    await user.click(toss)
    await user.keyboard("{Enter}")
    expect(screen.getByRole("status")).toHaveTextContent("2 fish")
    expect(toss).toHaveFocus()
  })
})
