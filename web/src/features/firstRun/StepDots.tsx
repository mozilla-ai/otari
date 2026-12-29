/**
 * The page's only progress: one square per stage, the current one inked, and
 * every one inked once the last is done.
 */
export function StepDots({
  count,
  current,
  isComplete = false,
}: {
  count: number
  current: number
  isComplete?: boolean
}) {
  return (
    <div
      role="img"
      aria-label={
        isComplete
          ? `All ${count} steps done`
          : `Step ${current + 1} of ${count}`
      }
      className="flex items-center gap-3"
    >
      {Array.from({ length: count }, (_, index) => (
        <span
          key={index}
          className={`size-1.5 shrink-0 ${isComplete || index === current ? "bg-[var(--color-text-subtle)]" : "bg-border-strong"}`}
        />
      ))}
    </div>
  )
}
