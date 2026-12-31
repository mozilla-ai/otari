import { ComboBox, Input, Label, ListBox, ListBoxItem } from "@heroui/react"
import type { KeyboardEvent as ReactKeyboardEvent } from "react"
import { useState } from "react"

import { ComboBoxEmpty } from "@/design-system/forms/ComboBoxEmpty"

export function FilterMultiComboBox({
  label,
  values,
  onChange,
  options,
  placeholder,
  maxVisible = 50,
  maxValues = 50,
  allowsCustom = false,
  isLoading = false,
  onOpenChange,
}: {
  label: string
  values: string[]
  onChange: (values: string[]) => void
  // `name` is what a person would type for an option whose label says more.
  options: { value: string; label: string; name?: string }[]
  // Shown while nothing is picked (e.g. "All users"); once something is, the
  // input reports the size of the selection instead.
  placeholder?: string
  maxVisible?: number
  // Ceiling on the selection, matching what the analytics endpoints accept for
  // one repeatable filter. Stopping here keeps a 51st pick from failing every
  // query on the page with a 422 the operator cannot read.
  maxValues?: number
  // When true, Enter adds whatever was typed, so a filter whose value space is not
  // enumerable (any model name the log might hold, not just the ones a windowed
  // suggestion list knows) can still be filtered on. The options stay suggestions.
  allowsCustom?: boolean
  /** While the options are still being read, so an empty menu says so rather than "nothing". */
  isLoading?: boolean
  /** Lets a caller read its options only once someone opens the menu. */
  onOpenChange?: (isOpen: boolean) => void
}) {
  const [text, setText] = useState("")

  const atLimit = values.length >= maxValues
  const query = text.trim().toLowerCase()
  const visible = options
    .filter((option) => !values.includes(option.value))
    .filter(
      (option) =>
        !query ||
        option.value.toLowerCase().includes(query) ||
        option.label.toLowerCase().includes(query),
    )
    .slice(0, maxVisible)

  const add = (value: string) => {
    if (atLimit || values.includes(value)) return
    onChange([...values, value])
  }

  // Free text commits on Enter: react-aria fires no selection for a value that is
  // not in the list, so the key event is the only signal. Skipped while an option is
  // highlighted (aria-activedescendant), because that Enter belongs to the option
  // and committing the partial query beside it would add two values from one press.
  //
  // Text that is exactly an option's value or name adds that option. A name
  // several options share adds nothing, since it does not say which. Only names
  // ignore case: two model ids may differ by case alone.
  const onInputKeyDown = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (!allowsCustom || event.key !== "Enter") return
    if (event.currentTarget.getAttribute("aria-activedescendant")) return
    const typed = text.trim()
    if (!typed) return
    const byValue = options.find(({ value }) => value === typed)
    const named = byValue
      ? [byValue]
      : options.filter(({ value, label, name }) =>
          [label, name].some(
            (one) => one !== value && one?.toLowerCase() === query,
          ),
        )
    const unpicked = named.filter(({ value }) => !values.includes(value))
    if (unpicked.length > 1) return
    if (named.length === 0) add(typed)
    else if (unpicked.length === 1) add(unpicked[0].value)
    setText("")
  }

  return (
    <ComboBox.Root
      allowsEmptyCollection
      allowsCustomValue={allowsCustom}
      menuTrigger="focus"
      onOpenChange={onOpenChange}
      inputValue={text}
      onInputChange={setText}
      // Never a committed selection of its own: the picked values live in
      // `values`, so the input stays a search box.
      selectedKey={null}
      // At the ceiling the remaining options are offered but inert, so the list
      // reads as "full" rather than silently swallowing a click.
      disabledKeys={atLimit ? visible.map((option) => option.value) : []}
      onSelectionChange={(key) => {
        if (key == null) return
        add(String(key))
        setText("")
      }}
      className="flex flex-col gap-1"
    >
      <Label className="text-caption">{label}</Label>
      <ComboBox.InputGroup>
        <Input
          placeholder={
            values.length === 0
              ? placeholder
              : `${values.length} selected${atLimit ? " (max)" : ""}`
          }
          autoComplete="off"
          onKeyDown={onInputKeyDown}
        />
        <ComboBox.Trigger />
      </ComboBox.InputGroup>
      <ComboBox.Popover>
        <ListBox
          items={visible}
          className="max-h-72 overflow-auto"
          // A filter still owes the operator a reason for an empty menu, even
          // though it never speaks a validation message.
          renderEmptyState={() => (
            <ComboBoxEmpty
              isSourceEmpty={
                isLoading ||
                options.every((option) => values.includes(option.value))
              }
              emptyMessage={
                isLoading ? "Loading…" : "Nothing left to filter by."
              }
              // `!atLimit` because Enter is inert at the ceiling: `add` returns
              // without changing `values`, so offering the key would promise
              // nothing.
              noMatchesMessage={
                allowsCustom && !atLimit
                  ? "No match. Press Enter to filter on what you typed."
                  : "No match."
              }
            />
          )}
        >
          {(option: { value: string; label: string }) => (
            <ListBoxItem id={option.value} textValue={option.label}>
              {option.label}
            </ListBoxItem>
          )}
        </ListBox>
      </ComboBox.Popover>
    </ComboBox.Root>
  )
}
