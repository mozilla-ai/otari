import type { ReactNode } from "react"
import { DismissChip } from "@/design-system/indicators/DismissChip"
import { Segmented } from "@/design-system/navigation/Segmented"
import { binName, type Period, periodsOf } from "./period"
import { dayMonth, startOfDay } from "./time"
import type { View } from "./useView"

/** What the page is narrowed to, latest choice of kind first to go. */
export const chipsOf = (
  view: View,
  period: Period,
  go: (next: Partial<View>) => void,
) => {
  const bin = period.edges.indexOf(view.at)
  return [
    ...(bin >= 0 && bin < period.edges.length - 1
      ? [
          {
            label: period.id === "today" ? "Hour" : "Day",
            value: binName(period, bin),
            onDismiss: () => go({ at: Number.NaN }),
          },
        ]
      : []),
    ...(view.model
      ? [
          {
            label: "Model",
            value: view.model,
            onDismiss: () => go({ model: "" }),
          },
        ]
      : []),
    ...(view.agent
      ? [
          {
            label: "Agent",
            value: view.agent,
            onDismiss: () => go({ agent: "" }),
          },
        ]
      : []),
  ]
}

const datesOf = (from: number, now: number) =>
  startOfDay(from) === startOfDay(now)
    ? dayMonth(now)
    : `${dayMonth(from)} to ${dayMonth(now)}`

export function Header({
  view,
  go,
  period,
  held,
  now,
  chips,
  children,
}: {
  view: View
  go: (next: Partial<View>) => void
  period: Period
  /** How many days there is something to show of. */
  held: number
  now: number
  chips: ReturnType<typeof chipsOf>
  /** What ran in the period, beside its dates. */
  children: ReactNode
}) {
  return (
    <header className="flex min-h-14 flex-wrap items-center gap-x-6 gap-y-3 border-b border-border px-(--pad) py-3">
      <p className="text-body">
        {period.id === "today" ? "Today" : datesOf(period.from, now)}
        <span className="ml-3 text-subtle">{children}</span>
      </p>
      <span className="flex flex-wrap items-center gap-x-4 pointer-coarse:gap-y-5">
        {chips.map((chip) => (
          <DismissChip key={chip.label} {...chip} />
        ))}
      </span>
      <span className="min-w-0 max-w-full sm:ml-auto">
        <Segmented
          label="Period"
          options={periodsOf(held)}
          value={view.period}
          onChange={(next) =>
            go({ period: next as View["period"], at: Number.NaN })
          }
        />
      </span>
    </header>
  )
}
