import type { ReactNode } from "react"

/**
 * A list of records that is not a `DataTable`. Each row pads itself with
 * `otari-gutter`. See design/lines.md.
 */
export function Collection({
  as: Element = "div",
  label,
  children,
}: {
  as?: "div" | "ul" | "ol"
  label?: string
  children: ReactNode
}) {
  return (
    <Element
      aria-label={label}
      className="otari-collection otari-bleed flex flex-col divide-y divide-border-subtle"
    >
      {children}
    </Element>
  )
}
