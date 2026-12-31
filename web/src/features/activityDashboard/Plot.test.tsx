import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { type Blocks, clearOf, Plot } from "./Plot"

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

it("leaves the browser's own shortcuts on the arrow, Home and End keys alone", async () => {
  const onPoint = vi.fn()
  render(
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
      pointing={{ bin: -1, onPoint }}
    >
      {null}
    </Plot>,
  )
  const slider = screen.getByRole("slider")
  slider.focus()
  await userEvent.keyboard("{Alt>}{ArrowLeft}{/Alt}")
  await userEvent.keyboard("{Meta>}{ArrowLeft}{/Meta}")
  await userEvent.keyboard("{Control>}{Home}{/Control}")
  await userEvent.keyboard("{Control>}{End}{/Control}")

  expect(onPoint).not.toHaveBeenCalled()
  for (const key of ["ArrowLeft", "ArrowRight", "Home", "End"]) {
    const event = new KeyboardEvent("keydown", {
      key,
      bubbles: true,
      cancelable: true,
    })
    slider.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  }
  expect(onPoint).toHaveBeenCalledTimes(4)
})

it.each([
  ["well before the end", 20, ["Dec 1", "Dec 15", "Dec 31"]],
  [
    "beside the last one, which is held inside the chart",
    28.6,
    ["Dec 1", "Dec 15"],
  ],
  ["over one of them", 14.5, ["Dec 1", "Dec 31"]],
  ["beside the first", 1.5, ["Dec 15", "Dec 31"]],
])("names the days that are clear of today, %s", (_, now, expected) => {
  const ticks = [
    { place: 0, label: "Dec 1" },
    { place: 14, label: "Dec 15" },
    { place: 31, label: "Dec 31" },
  ]
  const labels = (name: string) =>
    clearOf(name, now, ticks, 31, 750).map(({ label }) => label)
  expect(labels("Today")).toEqual(expected)
  expect(labels("")).toHaveLength(3)
})
