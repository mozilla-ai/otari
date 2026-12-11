import { type ReactNode, useState } from "react"
import { Field } from "@/design-system/forms/Field"

const MIDNIGHT = "00:00"

/** An ISO timestamp in the shape these inputs read, or "" when there is none. */
export function toDatetimeLocal(iso: string | null): string {
  if (!iso) return ""
  const at = new Date(iso)
  if (Number.isNaN(at.getTime())) return ""
  const pad = (value: number) => String(value).padStart(2, "0")
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())}T${pad(at.getHours())}:${pad(at.getMinutes())}`
}

/**
 * The expiry to send for these inputs' `value`, seeded from the key's `stored`
 * one. The inputs hold minutes, so a value left as seeded sends `stored` back
 * to the second.
 */
export function expiryToSend(
  value: string,
  stored: string | null,
): string | null {
  if (value === toDatetimeLocal(stored)) return stored
  return value ? new Date(value).toISOString() : null
}

/**
 * An expiry as a date and a time, with the time already at midnight.
 *
 * `value` is the datetime-local shape ("YYYY-MM-DDTHH:mm", local time), or ""
 * for no expiry. It is two inputs rather than one `datetime-local` because
 * that input reports "" until every segment is filled, so picking only a date
 * would silently create a key that never expires. The time is kept while no
 * date is set, so it can be chosen in either order.
 */
export function ExpiryFields({
  label,
  value,
  onChange,
  description,
  isRequired,
}: {
  label: string
  value: string
  onChange: (value: string) => void
  description: ReactNode
  /** Marks the date, which is the segment with no default of its own. */
  isRequired?: boolean
}) {
  const [date, time] = value ? value.split("T") : ["", undefined]
  const [pendingTime, setPendingTime] = useState(MIDNIGHT)
  const shownTime = time ?? pendingTime

  const changeDate = (next: string) => {
    if (!next) setPendingTime(shownTime)
    onChange(next ? `${next}T${shownTime || MIDNIGHT}` : "")
  }

  const changeTime = (next: string) => {
    setPendingTime(next)
    if (date) onChange(`${date}T${next || MIDNIGHT}`)
  }

  return (
    <div className="flex max-w-md gap-3">
      <div className="min-w-0 flex-1">
        <Field
          label={label}
          value={date}
          onChange={changeDate}
          type="date"
          description={description}
          isRequired={isRequired}
          shouldReserveMessage
        />
      </div>
      <div className="min-w-0 flex-1">
        <Field
          label="Time"
          value={shownTime}
          onChange={changeTime}
          type="time"
          description="Midnight unless changed."
          shouldReserveMessage
        />
      </div>
    </div>
  )
}
