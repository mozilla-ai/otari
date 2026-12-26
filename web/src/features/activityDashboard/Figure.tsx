import type { ReactNode } from "react"

/** The room of something not known yet, inside its own line of text. */
export const Blank = ({ className }: { className: string }) => (
  <span
    data-loading
    className={`inline-block h-[0.75em] max-w-full bg-surface-subtle align-middle ${className}`}
  />
)

/** A figure under its name, which is also what its color means in the chart. */
export function Figure({
  name,
  value,
  note,
  swatch,
  mark,
  isLarge,
}: {
  name: string
  /** Or null where it is not known yet. */
  value: ReactNode
  note?: ReactNode
  /** The color it is drawn in. */
  swatch?: string
  /** For what is not a plain color. */
  mark?: ReactNode
  isLarge?: boolean
}) {
  return (
    <div className="min-w-0">
      <span className="flex items-center gap-2 text-caption whitespace-nowrap">
        {swatch ? (
          <span aria-hidden className={`size-2 shrink-0 ${swatch}`} />
        ) : null}
        {mark}
        <span className="truncate">{name}</span>
      </span>
      <span
        className={`mt-0.5 block font-mono whitespace-nowrap text-foreground tabular-nums ${isLarge ? "text-xl leading-7" : "text-base leading-6"}`}
      >
        {value === null ? (
          <Blank className={isLarge ? "w-24" : "w-12"} />
        ) : (
          <span data-arrives>{value}</span>
        )}
      </span>
      {note ? (
        <span
          data-arrives
          className="mt-0.5 flex flex-wrap gap-x-2 text-caption text-subtle"
        >
          {note}
        </span>
      ) : null}
    </div>
  )
}
