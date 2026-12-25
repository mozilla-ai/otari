import type { ReactNode } from "react"

/**
 * The parts of a page, one under the other, with no gap between a line and
 * what it belongs to. See design/lines.md.
 */
export function PageStack({ children }: { children: ReactNode }) {
  return <div className="otari-stack min-w-0">{children}</div>
}
