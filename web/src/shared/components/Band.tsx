import type { ReactNode } from "react"
import { Section } from "@/design-system/layout/Section"

/** A section that opens with a heading row. */
export function Band({
  title,
  count,
  action,
  description,
  children,
}: {
  title: string
  count?: number
  action?: ReactNode
  description?: ReactNode
  children: ReactNode
}) {
  return (
    <Section>
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 flex-col gap-1">
          <h2 className="text-title">
            {title}
            {count !== undefined ? (
              <span className="ml-2 font-normal text-muted tabular-nums">
                {count}
              </span>
            ) : null}
          </h2>
          {description ? <p className="text-caption">{description}</p> : null}
        </div>
        {/* As tall as the title, so a taller action never moves it off its line. */}
        {action ? (
          <div className="flex h-6 shrink-0 items-center gap-2">{action}</div>
        ) : null}
      </div>
      {children}
    </Section>
  )
}
