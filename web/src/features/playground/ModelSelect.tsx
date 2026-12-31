import { useState } from "react"
import { FiChevronDown, FiStar } from "react-icons/fi"

import { Button, type ButtonSize } from "@/design-system/actions/Button"
import { SearchField } from "@/design-system/forms/SearchField"
import { Popover } from "@/design-system/overlays/Popover"

import {
  groupPlaygroundModels,
  type PlaygroundModel,
} from "./helpers/playgroundModels"

/**
 * The model picker: searchable, grouped by vendor, with pinned models on top.
 *
 * A `Popover` holding a search field and a list of buttons rather than the
 * shared `ComboBoxField`, and this is the one deliberate departure from "reach
 * for the primitive first". The rows here are not options: each carries a second
 * control, the pin, which has to be pressable without selecting the row, and a
 * react-aria collection has no room for a control inside an option (pressing
 * anywhere in one selects it). The alternative was a pin control somewhere else
 * entirely, which is what makes pinning a model something nobody discovers.
 */
export function ModelSelect({
  value,
  onChange,
  models,
  pinnedKeys,
  onTogglePin,
  canTogglePin = true,
  unavailableKeys,
  label,
  className = "",
  size = "md",
}: {
  /** The selected model's selector, or "" for none. */
  value: string
  onChange: (key: string) => void
  models: readonly PlaygroundModel[]
  pinnedKeys: readonly string[]
  onTogglePin: (key: string) => void
  /** False until the pins have been read, when a toggle cannot be written. */
  canTogglePin?: boolean
  /** Keys that cannot be picked here, such as the other panel's model. */
  unavailableKeys?: readonly string[]
  /** The accessible name, which is what tells the two compare pickers apart. */
  label: string
  className?: string
  size?: ButtonSize
}) {
  const [isOpen, setIsOpen] = useState(false)
  const [search, setSearch] = useState("")

  const unavailable = new Set(unavailableKeys ?? [])
  const pinned = new Set(pinnedKeys)
  const selectedLabel = models.find((model) => model.key === value)?.label ?? ""
  const groups = groupPlaygroundModels({ models, pinnedKeys, search })

  const select = (key: string) => {
    onChange(key)
    setIsOpen(false)
  }

  return (
    <Popover
      label={label}
      isOpen={isOpen}
      onOpenChange={(next) => {
        setIsOpen(next)
        // Cleared on open rather than on close, so the list is whole every time
        // it is opened without the previous query flashing away as it closes.
        if (next) setSearch("")
      }}
      placement="bottom"
      trigger={
        <Button
          size={size}
          aria-label={label}
          className={`min-h-11 md:min-h-0 justify-between ${className}`}
        >
          {/* The title lives on the span rather than the trigger: HeroUI's
              Button drops it before it reaches the button element. */}
          <span className="truncate" title={selectedLabel || undefined}>
            {selectedLabel || "Choose a model"}
          </span>
          <FiChevronDown aria-hidden className="size-4 shrink-0 text-muted" />
        </Button>
      }
    >
      <div className="flex w-96 max-w-[calc(100vw-2rem)] flex-col gap-2 p-2">
        <SearchField
          label={`Search ${label}`}
          value={search}
          onChange={setSearch}
          placeholder="Search models"
        />
        <div className="flex max-h-72 flex-col gap-1 overflow-y-auto">
          {groups.length === 0 ? (
            <p className="px-2 py-3 text-center text-sm text-muted">
              No models match.
            </p>
          ) : (
            groups.map((group, index) => (
              <div
                key={group.id}
                className={`flex flex-col ${
                  index > 0 ? "border-border border-t pt-2" : ""
                }`}
              >
                <span className="sticky top-0 z-10 bg-surface px-2 py-1 text-overline">
                  {group.label}
                </span>
                {group.models.map((model) => {
                  const isSelected = model.key === value
                  const isPinned = pinned.has(model.key)
                  return (
                    <div
                      key={model.key}
                      className="group/row flex items-center gap-1 rounded-md pr-1 transition-colors hover:bg-surface-subtle"
                    >
                      <button
                        type="button"
                        disabled={unavailable.has(model.key)}
                        onClick={() => select(model.key)}
                        className="flex min-h-11 min-w-0 flex-1 items-center justify-between gap-2 px-2 py-2 text-left text-sm text-foreground disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {/* Wrapped rather than truncated: a suffix is often the
                            only part of an id that tells two models apart. */}
                        <span className="wrap-anywhere">{model.label}</span>
                        {isSelected ? (
                          <span className="shrink-0 text-caption text-link">
                            Selected
                          </span>
                        ) : null}
                      </button>
                      <button
                        type="button"
                        aria-label={
                          isPinned ? `Unpin ${model.key}` : `Pin ${model.key}`
                        }
                        aria-pressed={isPinned}
                        disabled={!canTogglePin}
                        onClick={() => onTogglePin(model.key)}
                        className={`flex size-11 shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:bg-surface hover:text-foreground disabled:cursor-not-allowed disabled:opacity-40 ${
                          isPinned ? "text-link" : ""
                        }`}
                      >
                        <FiStar
                          aria-hidden
                          className={`size-4 ${isPinned ? "fill-current" : ""}`}
                        />
                      </button>
                    </div>
                  )
                })}
              </div>
            ))
          )}
        </div>
      </div>
    </Popover>
  )
}
