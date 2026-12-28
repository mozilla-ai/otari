import type { HTMLAttributes, ReactNode } from "react"

/**
 * One group of a page. It draws the line above itself from wall to wall, holds
 * its content on the gutter, and spaces a heading, a toolbar and a collection
 * inside it. See design/lines.md.
 *
 * There is no `className`, so a page cannot add a line or change the air here.
 */
export function Section({
  children,
  ...rest
}: {
  children: ReactNode
} & Omit<HTMLAttributes<HTMLElement>, "className" | "children">) {
  return (
    <section className="otari-section otari-bleed" {...rest}>
      <div className="otari-section__body otari-gutter">{children}</div>
    </section>
  )
}
