import { render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import type { TurnUsage } from "./helpers/playgroundTypes"
import { TurnReadout } from "./TurnReadout"

const usage: TurnUsage = {
  promptTokens: 12,
  completionTokens: 4,
  cachedTokens: 0,
  totalMs: 1000,
  ttftMs: undefined,
  tokensPerSecond: undefined,
  costUsd: undefined,
}

it("keeps unknown cost and timing out of the readout", () => {
  render(<TurnReadout usage={usage} />)
  expect(screen.getByText("12 in · 4 out · 1.0s")).toBeInTheDocument()
  expect(screen.queryByText(/price/i)).not.toBeInTheDocument()
  expect(screen.queryByText(/\$/)).not.toBeInTheDocument()
  expect(screen.queryByText(/ttft/)).not.toBeInTheDocument()
  expect(screen.queryByText(/cached/)).not.toBeInTheDocument()
})

it("shows the billed cost with its tool charges in the tooltip", () => {
  render(
    <TurnReadout usage={{ ...usage, costUsd: 0.0124, toolCostUsd: 0.01 }} />,
  )
  expect(screen.getByText("$0.012")).toHaveAttribute(
    "title",
    "Includes $0.010 for tools",
  )
})
