import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { describe, expect, it, vi } from "vitest"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"

const SOURCES = [
  { value: "", label: "All" },
  { value: "gateway", label: "Gateway" },
  { value: "claude-code", label: "Claude Code" },
]

describe("FilterSelect", () => {
  function Harness({
    isLoading = false,
    onOpenChange,
    onChange,
  }: {
    isLoading?: boolean
    onOpenChange?: (isOpen: boolean) => void
    onChange?: (value: string) => void
  }) {
    const [value, setValue] = useState("")
    return (
      <FilterSelect
        label="Source"
        value={value}
        onChange={(next) => {
          setValue(next)
          onChange?.(next)
        }}
        options={SOURCES}
        isLoading={isLoading}
        onOpenChange={onOpenChange}
      />
    )
  }

  const open = async (user: ReturnType<typeof userEvent.setup>) => {
    await user.click(screen.getByRole("button", { name: /Source/ }))
  }

  it("says the options are loading below the ones it has", async () => {
    const user = userEvent.setup()
    render(<Harness isLoading />)
    await open(user)

    expect(
      await screen.findByRole("option", { name: "Gateway" }),
    ).toBeInTheDocument()
    expect(await screen.findByText("Loading…")).toBeInTheDocument()
  })

  it("offers no option for the loading row, so it cannot become the filter", async () => {
    // react-aria drops a NUL byte from an item id, so a sentinel-keyed option is
    // pickable: it would push the sentinel into the filter, and once the value
    // came back as an option of its own the collection refused the duplicate key.
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness isLoading onChange={onChange} />)
    await open(user)

    await screen.findByText("Loading…")
    expect(
      screen.queryByRole("option", { name: "Loading…" }),
    ).not.toBeInTheDocument()
    expect(onChange).not.toHaveBeenCalled()
  })

  it("drops the loading row once the options have arrived", async () => {
    const user = userEvent.setup()
    const { rerender } = render(<Harness isLoading />)
    await open(user)
    expect(await screen.findByText("Loading…")).toBeInTheDocument()

    rerender(<Harness isLoading={false} />)
    await waitFor(() =>
      expect(screen.queryByText("Loading…")).not.toBeInTheDocument(),
    )
  })

  it("reports when its menu opens, which is when a caller reads its options", async () => {
    const user = userEvent.setup()
    const onOpenChange = vi.fn()
    render(<Harness onOpenChange={onOpenChange} />)

    // Nothing is reported before the menu opens: a filter bar reads its option
    // summary on this signal, not on the page's first render.
    expect(onOpenChange).not.toHaveBeenCalled()

    await open(user)
    await screen.findByRole("option", { name: "Gateway" })
    expect(onOpenChange).toHaveBeenCalledWith(true)
  })

  it("reports the value of the option that was picked", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)
    await open(user)

    await user.click(await screen.findByRole("option", { name: "Gateway" }))
    expect(onChange).toHaveBeenLastCalledWith("gateway")
    expect(screen.getByRole("button", { name: /Gateway/ })).toBeInTheDocument()
  })
})
