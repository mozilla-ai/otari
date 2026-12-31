import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { describe, expect, it, vi } from "vitest"
import { FilterMultiComboBox } from "@/design-system/navigation/FilterMultiComboBox"

describe("FilterMultiComboBox", () => {
  function Harness({
    initial = [],
    onChange,
    maxValues,
    allowsCustom,
    options = [
      { value: "gpt-5.6", label: "gpt-5.6" },
      { value: "claude-sonnet-5", label: "claude-sonnet-5" },
    ],
    isLoading,
  }: {
    initial?: string[]
    onChange?: (values: string[]) => void
    maxValues?: number
    allowsCustom?: boolean
    options?: { value: string; label: string; name?: string }[]
    isLoading?: boolean
  }) {
    const [values, setValues] = useState<string[]>(initial)
    return (
      <FilterMultiComboBox
        label="Model"
        values={values}
        onChange={(next) => {
          setValues(next)
          onChange?.(next)
        }}
        options={options}
        placeholder="All models"
        maxValues={maxValues}
        allowsCustom={allowsCustom}
        isLoading={isLoading}
      />
    )
  }

  it("accumulates picks and drops the picked options from the list", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.click(await screen.findByRole("option", { name: "gpt-5.6" }))
    expect(onChange).toHaveBeenLastCalledWith(["gpt-5.6"])

    // The list stays open on what is left, so a comparison is one gesture; a
    // picked value is not offered again (picking it twice would be a no-op).
    expect(
      screen.queryByRole("option", { name: "gpt-5.6" }),
    ).not.toBeInTheDocument()
    await user.click(
      await screen.findByRole("option", { name: "claude-sonnet-5" }),
    )
    expect(onChange).toHaveBeenLastCalledWith(["gpt-5.6", "claude-sonnet-5"])

    // The input reports the size of the selection: the values themselves are the
    // page's chips, not text crammed into the box.
    expect(input).toHaveAttribute("placeholder", "2 selected")
  })

  it("narrows the list as you type without committing the text", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "claude")
    expect(
      screen.queryByRole("option", { name: "gpt-5.6" }),
    ).not.toBeInTheDocument()
    expect(
      await screen.findByRole("option", { name: "claude-sonnet-5" }),
    ).toBeInTheDocument()
    // Typing alone filters nothing: only a picked option becomes a filter value.
    expect(onChange).not.toHaveBeenCalled()
  })

  it("commits typed text on Enter when custom values are allowed", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} allowsCustom />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "unlisted-model")
    await user.keyboard("{Enter}")

    expect(onChange).toHaveBeenLastCalledWith(["unlisted-model"])
  })

  it("does not also commit the query when Enter picks a highlighted option", async () => {
    // One press must add one value. Arrowing onto an option and pressing Enter
    // selects it; committing the partial text beside it would add "claude" as well.
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} allowsCustom />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "claude")
    await user.keyboard("{ArrowDown}")
    await user.keyboard("{Enter}")

    expect(onChange).toHaveBeenCalledTimes(1)
    expect(onChange).toHaveBeenLastCalledWith(["claude-sonnet-5"])
  })

  it("takes a typed option name as that option's value, not as custom text", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(
      <Harness
        onChange={onChange}
        allowsCustom
        options={[
          { value: "key_abc123", label: "production" },
          { value: "key_def456", label: "staging" },
        ]}
      />,
    )

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "production")
    await user.keyboard("{Enter}")

    expect(onChange).toHaveBeenLastCalledWith(["key_abc123"])
  })

  it.each([
    ["the plain name of an option labeled with its id", "ana", "usr_1"],
    ["a value, even where another option has it as its name", "usr_1", "usr_1"],
    ["text no option has", "usr_9", "usr_9"],
    ["a value that differs from an option's by case", "acme:Foo", "acme:Foo"],
  ])("adds %s on Enter", async (_, typed, added) => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(
      <Harness
        onChange={onChange}
        allowsCustom
        options={[
          { value: "usr_1", label: "Ana (usr_1)", name: "Ana" },
          { value: "usr_2", label: "usr_1 (usr_2)", name: "usr_1" },
          { value: "acme:foo", label: "acme:foo" },
        ]}
      />,
    )

    await user.type(screen.getByRole("combobox", { name: "Model" }), typed)
    await user.keyboard("{Enter}")

    expect(onChange).toHaveBeenLastCalledWith([added])
  })

  it.each([
    [
      "the other option of that name",
      ["key_abc123"],
      ["key_abc123", "key_def456"],
    ],
    ["nothing once both are picked", ["key_abc123", "key_def456"], undefined],
  ])("adds %s when a typed name is already picked", async (_, picked, next) => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(
      <Harness
        initial={picked}
        onChange={onChange}
        allowsCustom
        options={[
          { value: "key_abc123", label: "production" },
          { value: "key_def456", label: "production" },
        ]}
      />,
    )

    await user.type(
      screen.getByRole("combobox", { name: "Model" }),
      "production{Enter}",
    )

    if (next) expect(onChange).toHaveBeenLastCalledWith(next)
    else expect(onChange).not.toHaveBeenCalled()
  })

  it("adds nothing on Enter when several options share the typed name", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(
      <Harness
        onChange={onChange}
        allowsCustom
        options={[
          { value: "key_abc123", label: "production" },
          { value: "key_def456", label: "production" },
        ]}
      />,
    )

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "production")
    await user.keyboard("{Enter}")

    expect(onChange).not.toHaveBeenCalled()
  })

  it("ignores Enter on typed text when custom values are not allowed", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "not-an-option")
    await user.keyboard("{Enter}")

    expect(onChange).not.toHaveBeenCalled()
  })

  it("stops at the value ceiling the endpoints accept", async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} maxValues={1} />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.click(await screen.findByRole("option", { name: "gpt-5.6" }))
    expect(onChange).toHaveBeenLastCalledWith(["gpt-5.6"])

    // Past the ceiling the remaining options are inert rather than a pick that
    // 422s every query on the page, and the input says the set is full.
    expect(input).toHaveAttribute("placeholder", "1 selected (max)")
    const remaining = await screen.findByRole("option", {
      name: "claude-sonnet-5",
    })
    expect(remaining).toHaveAttribute("aria-disabled", "true")
    await user.click(remaining)
    expect(onChange).toHaveBeenCalledTimes(1)
  })

  it("says the options are loading rather than nothing left to filter by", async () => {
    const user = userEvent.setup()
    render(<Harness options={[]} isLoading />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    expect(await screen.findByText("Loading…")).toBeInTheDocument()
    expect(
      screen.queryByText("Nothing left to filter by."),
    ).not.toBeInTheDocument()
  })

  it("still commits a typed value while the options are loading", async () => {
    // The suggestions are only ever suggestions here, so a read still in flight
    // is no reason to refuse a pasted id.
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness options={[]} isLoading allowsCustom onChange={onChange} />)

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "unlisted-model")
    await user.keyboard("{Enter}")

    expect(onChange).toHaveBeenLastCalledWith(["unlisted-model"])
  })
})
