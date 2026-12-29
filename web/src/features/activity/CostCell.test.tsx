import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import type { UsageEntry } from "@/client"
import { entry } from "@/tests/activity"
import { CostCell } from "./CostCell"

function moved(overrides: Partial<UsageEntry> = {}): UsageEntry {
  return entry({
    provider: "fireworks",
    model: "deepseek-v3.2",
    cost: 0.0167,
    first_choice_cost: 0.0077,
    routing_move: "fallback",
    routing_plan: {
      first_choice: "deepseek:deepseek-v3.2",
      same_model: true,
      pinned: false,
    },
    ...overrides,
  })
}

describe("CostCell", () => {
  it("adds what the request paid over its first choice's rates", () => {
    render(<CostCell entry={moved()} />)

    expect(screen.getByText("$0.017")).toBeInTheDocument()
    expect(screen.getByText("+$0.0090").parentElement).toHaveClass(
      "text-mono-caption",
      "text-warning",
    )
    expect(
      screen.getByText("0.0090 dollars over DeepSeek's rates"),
    ).toHaveClass("sr-only")
  })

  it("shows the cost alone when the first choice has no price", () => {
    const { container } = render(
      <CostCell entry={moved({ first_choice_cost: null })} />,
    )
    expect(container).toHaveTextContent(/^\$0\.017$/)
  })

  it("shows no difference for an unpriced request", () => {
    const { container } = render(<CostCell entry={moved({ cost: null })} />)
    expect(container).toHaveTextContent(/^—$/)
  })

  it("shows no difference on a row that did not move", () => {
    const { container } = render(
      <CostCell entry={moved({ routing_move: null })} />,
    )
    expect(container).toHaveTextContent(/^\$0\.017$/)
  })
})
