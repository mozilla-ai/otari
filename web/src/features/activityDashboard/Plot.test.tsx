import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { type Blocks, Plot } from "./Plot"

it("opens the block pointed at, or the day once it is drawn with fewer", async () => {
  const onPick = vi.fn()
  const onOpen = vi.fn()
  const plot = (blocks: Pick<Blocks, "at" | "count">) => (
    <Plot
      label="Spent"
      said=""
      width={100}
      height={100}
      bins={2}
      drawn={2}
      now={2}
      nowName="Today"
      ticks={[]}
      pointing={{ bin: 1, onPoint: vi.fn(), onPick }}
      blocks={{ ...blocks, under: () => -1, onPoint: vi.fn(), onOpen }}
    >
      {null}
    </Plot>
  )
  const { rerender } = render(plot({ at: 2, count: () => 3 }))
  screen.getByRole("slider").focus()
  await userEvent.keyboard("{Enter}")
  expect(onOpen).toHaveBeenCalledExactlyOnceWith(1, 2)
  rerender(plot({ at: 2, count: () => 1 }))
  await userEvent.keyboard("{Enter}")
  expect(onOpen).toHaveBeenCalledOnce()
  expect(onPick).toHaveBeenCalledExactlyOnceWith(1)
})
