import { DismissChip } from "@/design-system/indicators/DismissChip"
import { truncateLabel } from "@/features/workspaces/access/providerFilters"

/**
 * One name on a filter list, with its remove. A long name is cut near 32
 * characters and keeps the whole of it in a `title` and the remove's label.
 */
export function FilterChip({
  label,
  onRemove,
  isDisabled = false,
}: {
  label: string
  onRemove: () => void
  isDisabled?: boolean
}) {
  const { text, isTruncated } = truncateLabel(label)
  const value = (
    <span
      title={isTruncated ? label : undefined}
      className="min-w-0 break-words"
    >
      {text}
    </span>
  )
  if (isDisabled) {
    return (
      <span className="inline-flex min-h-6 items-center text-mono-caption text-foreground">
        {value}
      </span>
    )
  }
  return (
    <DismissChip
      value={value}
      onDismiss={onRemove}
      dismissLabel={`Remove ${label}`}
    />
  )
}
