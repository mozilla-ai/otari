import { cn } from "@heroui/react"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from "react"
import { Input } from "react-aria-components"
import { FiSearch, FiX } from "react-icons/fi"

import { Kbd } from "@/design-system/indicators/Kbd"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import { useWarmRow } from "./PageWarmer"
import { NAV_ICON_CLASS, NAV_TRANSITION, navRowClass } from "./rowStyles"
import {
  type SettingsEntry,
  type SettingsResult,
  searchSettings,
} from "./settingsEntries"

// Not "Search settings", which is the Gateway page's own filter beside it.
const LABEL = "Search all settings"
/**
 * The settings rail's search: a field above the groups, whose results take
 * their place while something is typed. The caller holds the query, because it
 * is what hides the groups.
 */
export function SettingsSearch({
  entries,
  query,
  onQueryChange,
  isCollapsed,
  onExpand,
  isShortcutOn,
  onOpened,
}: {
  entries: readonly SettingsEntry[]
  query: string
  onQueryChange: (query: string) => void
  isCollapsed: boolean
  /** Widens the rail, which has no room for a field when collapsed. */
  onExpand: () => void
  /** False while the rail is off screen in a shut drawer. */
  isShortcutOn: boolean
  /** A result was opened in this window; `setting` is what to show on its page. */
  onOpened: (
    entry: SettingsEntry,
    arrived: Promise<void>,
    setting: string | undefined,
  ) => void
}) {
  const navigate = useNavigate()
  const inputRef = useRef<HTMLInputElement>(null)
  const isFocusOwed = useRef(false)
  const listId = useId()
  const optionId = (index: number) => `${listId}-${index}`
  const [activeIndex, setActiveIndex] = useState(0)

  const results = searchSettings(query, entries)
  const active = Math.min(activeIndex, Math.max(results.length - 1, 0))
  const isSearching = !isCollapsed && query.trim() !== ""
  const hasResults = isSearching && results.length > 0

  const change = (next: string) => {
    setActiveIndex(0)
    onQueryChange(next)
  }

  // The field does not exist until the rail is wide again.
  useEffect(() => {
    if (isCollapsed || !isFocusOwed.current) return
    isFocusOwed.current = false
    inputRef.current?.focus()
  }, [isCollapsed])

  const expandAndFocus = useCallback(() => {
    isFocusOwed.current = true
    onExpand()
  }, [onExpand])

  useEffect(() => {
    if (!isShortcutOn) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing) return
      // By the character: some layouts type "/" with Shift.
      if (event.key !== "/") return
      if (event.metaKey || event.ctrlKey || event.altKey) return
      if (
        event.target instanceof Element &&
        event.target.closest(
          'input, textarea, select, [contenteditable="true"], [role="dialog"], [role="alertdialog"]',
        )
      ) {
        return
      }
      event.preventDefault()
      if (isCollapsed) {
        expandAndFocus()
        return
      }
      inputRef.current?.focus()
      inputRef.current?.select()
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [isShortcutOn, isCollapsed, expandAndFocus])

  // Leaving the settings rail forgets the search.
  useEffect(() => () => onQueryChange(""), [onQueryChange])

  const open = ({ entry, item }: SettingsResult) => {
    change("")
    onOpened(
      entry,
      // Once the page has changed, or the one being left could hold the name.
      navigate({
        to: entry.to,
        params: entry.params,
        search: entry.search,
      }),
      item?.label,
    )
  }

  const onKeyDown = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return
    if (event.key === "Escape" && query !== "") {
      // Kept from the drawer, which would close a level on the same press.
      event.preventDefault()
      event.stopPropagation()
      change("")
      return
    }
    if (!hasResults) return
    const step =
      event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0
    if (step !== 0) {
      event.preventDefault()
      const next = (active + step + results.length) % results.length
      setActiveIndex(next)
      // jsdom has no `scrollIntoView`.
      document
        .getElementById(optionId(next))
        ?.scrollIntoView?.({ block: "nearest" })
      return
    }
    if (event.key === "Enter") {
      event.preventDefault()
      open(results[active])
    }
  }

  if (isCollapsed) {
    return (
      <Tooltip content={LABEL} placement="right">
        {(trigger) => (
          <button
            {...trigger}
            type="button"
            aria-label={LABEL}
            aria-keyshortcuts="/"
            onClick={expandAndFocus}
            className={cn(
              navRowClass({ isCollapsed: true }),
              "w-full shrink-0 cursor-pointer",
            )}
          >
            <FiSearch aria-hidden="true" className={NAV_ICON_CLASS} />
          </button>
        )}
      </Tooltip>
    )
  }

  return (
    <search
      aria-label="Settings"
      className={cn(
        "flex flex-col gap-2",
        isSearching ? "min-h-0 flex-1" : "shrink-0",
      )}
    >
      {/* A row's lanes and height, so the glyph and the text line up with the
          rows under it. */}
      <div
        className={cn(
          "flex min-h-8 shrink-0 items-center gap-2 rounded-lg border-l-2 border-transparent px-3 text-muted hover:bg-surface-alt focus-within:bg-surface-alt has-data-focus-visible:otari-focus-ring pointer-coarse:min-h-11",
          NAV_TRANSITION,
        )}
      >
        <FiSearch aria-hidden="true" className={NAV_ICON_CLASS} />
        <Input
          ref={inputRef}
          type="text"
          role="combobox"
          aria-label={LABEL}
          aria-autocomplete="list"
          aria-expanded={hasResults}
          aria-controls={hasResults ? listId : undefined}
          aria-activedescendant={hasResults ? optionId(active) : undefined}
          aria-keyshortcuts="/"
          autoComplete="off"
          spellCheck={false}
          placeholder="Search"
          value={query}
          onChange={(event) => change(event.target.value)}
          onKeyDown={onKeyDown}
          // 16px on touch, under which iOS zooms the page into the field.
          className="min-w-0 flex-1 self-stretch bg-transparent text-shell-label font-medium text-foreground outline-none placeholder:text-muted pointer-coarse:text-base"
        />
        {query === "" ? (
          <span aria-hidden="true" className="shrink-0 pointer-coarse:hidden">
            <Kbd keys={["/"]} />
          </span>
        ) : (
          <button
            type="button"
            aria-label="Clear search"
            onClick={() => {
              change("")
              inputRef.current?.focus()
            }}
            className="-mr-1.5 flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-md hover:text-foreground focus-visible:otari-focus-ring pointer-coarse:-mr-3 pointer-coarse:size-11"
          >
            <FiX aria-hidden="true" className="size-4" />
          </button>
        )}
      </div>
      {hasResults ? (
        <div
          id={listId}
          role="listbox"
          aria-label="Settings results"
          className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto overflow-x-hidden"
        >
          {results.map((result, index) => (
            <ResultRow
              key={result.id}
              id={optionId(index)}
              result={result}
              isActive={index === active}
              onPoint={() => setActiveIndex(index)}
              onOpen={() => open(result)}
            />
          ))}
        </div>
      ) : null}
      {isSearching ? (
        <p
          role="status"
          className={hasResults ? "sr-only" : "px-3 text-caption"}
        >
          {hasResults ? null : "No settings found"}
        </p>
      ) : null}
    </search>
  )
}

function ResultRow({
  id,
  result: { entry, label, caption },
  isActive,
  onPoint,
  onOpen,
}: {
  id: string
  result: SettingsResult
  isActive: boolean
  onPoint: () => void
  onOpen: () => void
}) {
  const warmRow = useWarmRow(entry.to)
  const Icon = entry.icon
  return (
    <Link
      {...warmRow}
      id={id}
      role="option"
      aria-selected={isActive}
      // Focus stays in the field; the arrow keys move the choice.
      tabIndex={-1}
      to={entry.to}
      params={entry.params}
      search={entry.search}
      onMouseMove={onPoint}
      onClick={(event) => {
        // A new tab leaves this one, and its search, as they are.
        if (event.metaKey || event.ctrlKey || event.shiftKey) return
        event.preventDefault()
        onOpen()
      }}
      className={cn(
        navRowClass(),
        "w-full shrink-0 py-1.5",
        // Hover's fill, not the selected row's: that one marks the current page.
        isActive && "bg-surface-alt text-foreground",
      )}
    >
      <Icon className={NAV_ICON_CLASS} aria-hidden="true" />
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="truncate" title={label}>
          {label}
        </span>
        <span className="truncate text-caption" title={caption}>
          {caption}
        </span>
      </span>
    </Link>
  )
}
