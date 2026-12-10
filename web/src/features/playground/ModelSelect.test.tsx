import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import type { PlaygroundModel } from "./helpers/playgroundModels"
import { ModelSelect } from "./ModelSelect"

// Two ids that differ only at the end, which is what the picker has to make
// tellable apart.
const INSTRUCT = "qwen/qwen3-235b-a22b-instruct-2507"
const THINKING = "qwen/qwen3-235b-a22b-thinking-2507"

const MODELS: PlaygroundModel[] = [
  { key: INSTRUCT, vendor: "Qwen", label: INSTRUCT },
  { key: THINKING, vendor: "Qwen", label: THINKING },
]

function renderSelect(value = INSTRUCT) {
  return render(
    <ModelSelect
      label="Model"
      value={value}
      models={MODELS}
      pinnedKeys={[]}
      onTogglePin={vi.fn()}
      onChange={vi.fn()}
    />,
  )
}

describe("the model picker", () => {
  it("shows the selected model's whole id on hover", () => {
    renderSelect()

    const trigger = screen.getByRole("button", { name: "Model" })
    expect(within(trigger).getByTitle(INSTRUCT)).toHaveTextContent(INSTRUCT)
  })

  it("wraps each row's whole id rather than truncating it", async () => {
    const user = userEvent.setup()
    renderSelect()

    await user.click(screen.getByRole("button", { name: "Model" }))
    const dialog = await screen.findByRole("dialog")

    // Anchored at the start because the pin control beside the row carries the
    // same id in its own accessible name.
    const row = within(dialog).getByRole("button", {
      name: new RegExp(`^${THINKING}`),
    })
    const label = within(row).getByText(THINKING)
    expect(label).not.toHaveClass("truncate")
    expect(label).toHaveClass("wrap-anywhere")
  })
})
