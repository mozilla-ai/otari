import type { ReactNode } from "react"
import { Dot } from "@/design-system/indicators/Dot"

export function InfoBanner({
  tone = "info",
  children,
}: {
  tone?: "info" | "warning"
  children: ReactNode
}) {
  // A fact stated between two lines on a page, and by space alone inside a
  // section or a dialog; never a tinted box. An informational banner here
  // is almost always a ceiling ("this deployment has no sandbox", "an admin sets
  // this"), which is a fact about the deployment rather than a problem with it,
  // so it reads on the muted rung behind a subtle dot. A caution keeps the
  // danger dot and the same muted prose: the dot says "worth noticing" and the
  // words say what.
  return (
    <div className="otari-banner otari-bleed">
      <div className="otari-gutter flex items-start gap-3 py-3 text-sm text-muted">
        <Dot
          className={`mt-2 ${tone === "warning" ? "bg-danger" : "bg-text-subtle"}`}
        />
        {/* The line spans the page; the words keep a readable measure. */}
        <div className="min-w-0 max-w-prose">{children}</div>
      </div>
    </div>
  )
}
