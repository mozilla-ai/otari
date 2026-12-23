import { useState } from "react"
import { FiPlus } from "react-icons/fi"

import { Button } from "@/design-system/actions/Button"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { SettingRow } from "@/design-system/layout/SettingRow"
import { FilterChip } from "@/features/workspaces/access/FilterChip"
import {
  CHIP_LIMIT,
  foldName,
} from "@/features/workspaces/access/providerFilters"
import { formatNumber } from "@/shared/helpers/format"

/** One list a level above holds, and the words that introduce it. */
export interface InheritedList {
  label: string
  names: readonly string[]
}

function InheritedNames({
  label,
  names,
  rowLabel,
  labelOf,
}: InheritedList & {
  rowLabel: string
  labelOf: (name: string) => string
}) {
  const [isExpanded, setExpanded] = useState(false)
  const shown = isExpanded ? names : names.slice(0, CHIP_LIMIT)
  const hidden = names.length - shown.length
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2">
      <span className="text-caption text-subtle">{label}</span>
      <ul
        aria-label={`${label}: ${rowLabel}`}
        className="flex min-w-0 flex-wrap items-center gap-2"
      >
        {shown.map((name) => (
          <li
            key={foldName(name)}
            className="min-w-0 max-w-full break-words border border-border-strong px-2 py-1 text-mono-caption text-muted"
          >
            {labelOf(name)}
          </li>
        ))}
      </ul>
      {hidden > 0 || isExpanded ? (
        <Button
          size="sm"
          variant="ghost"
          aria-expanded={isExpanded}
          onPress={() => setExpanded((open) => !open)}
        >
          {isExpanded ? "Show fewer" : `+${formatNumber(hidden)} more`}
        </Button>
      ) : null}
    </div>
  )
}

/**
 * One filter list as a settings row: what it does, the names it holds as
 * removable chips, and the Add that opens its dialog. Past eight names the
 * rest fold behind "+N more", so a long list never walls off the page.
 */
export function FilterListRow({
  label,
  help,
  names,
  labelOf,
  emptyText,
  isLoading,
  isUnread,
  isEditable,
  isDisabled,
  onAdd,
  onRemove,
  inherited = [],
}: {
  label: string
  help: string
  names: readonly string[]
  labelOf: (name: string) => string
  /** What an empty list means, in its own words: "All providers", "None". */
  emptyText: string
  isLoading: boolean
  /** The stored list could not be read, so an empty one would say something false. */
  isUnread: boolean
  /** Whether the caller may change the list at all. */
  isEditable: boolean
  /** Holds the controls while the list cannot be trusted or a write is in flight. */
  isDisabled: boolean
  onAdd: () => void
  onRemove: (name: string) => void
  /** Lists set above this scope, shown read-only under the row's own names. */
  inherited?: readonly InheritedList[]
}) {
  const [isExpanded, setExpanded] = useState(false)
  const shown = isExpanded ? names : names.slice(0, CHIP_LIMIT)
  const hidden = names.length - shown.length
  const note = isLoading ? (
    <Skeleton className="mt-1.5 h-5 w-40" />
  ) : isUnread ? null : names.length === 0 ? (
    <p className="text-sm text-muted">{emptyText}</p>
  ) : (
    <ul
      aria-label={label}
      className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 pointer-coarse:gap-y-5"
    >
      {shown.map((name) => (
        <li key={foldName(name)} className="min-w-0 max-w-full">
          <FilterChip
            label={labelOf(name)}
            isDisabled={!isEditable || isDisabled}
            onRemove={() => onRemove(name)}
          />
        </li>
      ))}
      {hidden > 0 || isExpanded ? (
        <li>
          <Button
            size="sm"
            variant="ghost"
            aria-expanded={isExpanded}
            onPress={() => setExpanded((open) => !open)}
          >
            {isExpanded ? "Show fewer" : `+${formatNumber(hidden)} more`}
          </Button>
        </li>
      ) : null}
    </ul>
  )
  return (
    <SettingRow
      label={label}
      help={help}
      note={
        <>
          {note}
          {isLoading || isUnread
            ? null
            : inherited.map((list) => (
                <InheritedNames
                  key={list.label}
                  {...list}
                  rowLabel={label}
                  labelOf={labelOf}
                />
              ))}
        </>
      }
      control={
        <Button
          size="sm"
          fullWidth
          className="min-h-11 md:w-auto md:min-h-9"
          aria-label={`Add ${label.toLowerCase()}`}
          isDisabled={!isEditable || isDisabled || isLoading}
          onPress={onAdd}
        >
          <FiPlus aria-hidden className="h-3.5 w-3.5" />
          <span className="md:hidden">Add {label.toLowerCase()}</span>
          <span className="max-md:hidden">Add</span>
        </Button>
      }
    />
  )
}
