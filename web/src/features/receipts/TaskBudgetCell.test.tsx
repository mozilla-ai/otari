import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { TaskBudgetCell } from "@/features/receipts/TaskBudgetCell"
import { taskBudget } from "@/tests/fixtures"

function bar(container: HTMLElement) {
  return container.querySelector<HTMLElement>("[style]")
}

describe("TaskBudgetCell", () => {
  it("shows a dash with no budget", () => {
    render(<TaskBudgetCell budget={null} />)
    expect(screen.getByText("—")).toBeVisible()
  })

  it("shows a dash when the budget has no limit", () => {
    render(
      <TaskBudgetCell budget={taskBudget({ limit_usd: null, source: null })} />,
    )
    expect(screen.getByText("—")).toBeVisible()
  })

  it("shows what is spent of the limit, as a bar", () => {
    const { container } = render(<TaskBudgetCell budget={taskBudget()} />)
    expect(screen.getByText(/\$1\.50 of \$5\.00/)).toBeVisible()
    expect(screen.queryByText("auto")).toBeNull()
    expect(bar(container)?.style.width).toBe("30%")
    expect(screen.queryByText("The budget is spent.")).toBeNull()
    expect(screen.queryByText(/over/)).toBeNull()
  })

  it("tags a budget read from history as auto", () => {
    render(
      <TaskBudgetCell
        budget={taskBudget({ source: "history", suggested_usd: 5 })}
      />,
    )
    expect(screen.getByText("auto")).toBeVisible()
  })

  it("says the budget is spent at exactly the limit", () => {
    const { container } = render(
      <TaskBudgetCell budget={taskBudget({ spent_usd: 5 })} />,
    )
    expect(screen.getByText("The budget is spent.")).toBeInTheDocument()
    expect(bar(container)?.style.width).toBe("100%")
  })

  it("caps the bar and says over when the spend is past the limit", () => {
    const { container } = render(
      <TaskBudgetCell budget={taskBudget({ spent_usd: 12 })} />,
    )
    expect(screen.getByText(/\$12\.00 of \$5\.00 over/)).toBeVisible()
    expect(bar(container)?.style.width).toBe("100%")
  })
})
