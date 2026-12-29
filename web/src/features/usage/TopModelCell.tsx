import { Skeleton } from "@/design-system/feedback/Skeleton"
import { topModelShare } from "@/features/usage/topModel"
import type { TopModelState } from "@/features/usage/useTopModels"

/**
 * A row's top model and its share of the row's spend: a lane of the tables
 * that break spend down by person or key.
 */
export function TopModelCell({
  state,
  rowCost,
  isInline,
}: {
  state: TopModelState | undefined
  rowCost: number
  /** On a card the model and its share share a line, and may wrap. */
  isInline: boolean
}) {
  if (!state || state.status === "none") {
    return <span className="text-muted">—</span>
  }
  if (state.status === "loading")
    return <TopModelPlaceholder isInline={isInline} />
  if (state.status === "failed" || !state.top) {
    return <span className="text-caption">Not loaded</span>
  }
  const { top } = state
  return (
    <span
      className={
        isInline
          ? "flex flex-wrap items-baseline gap-x-2"
          : "flex min-w-0 flex-col gap-0.5"
      }
    >
      <span
        className={`text-foreground [overflow-wrap:anywhere] ${isInline ? "" : "line-clamp-1"}`}
        title={top.spellings.join("\n") || top.name}
      >
        {top.name}
      </span>
      <span className="text-caption">{topModelShare(top, rowCost)}</span>
    </span>
  )
}

/**
 * The cell while its model is read, in the loaded cell's lines: the name's,
 * and on a table row the share's under it, so a row keeps its height from
 * loading through a refetch to loaded. Each line is a zero-width space in the
 * line's own type, which is what sets the line's height.
 */
export function TopModelPlaceholder({ isInline }: { isInline: boolean }) {
  const name = (
    <span className="flex items-center">
      {"\u200b"}
      <Skeleton className="h-2.5 w-28" />
    </span>
  )
  if (isInline) return name
  return (
    <span className="flex min-w-0 flex-col gap-0.5">
      {name}
      <span className="flex items-center text-caption">
        {"\u200b"}
        <Skeleton className="h-2.5 w-20" />
      </span>
    </span>
  )
}
