import { Chip } from "@/design-system/indicators/Chip"

import type { Observation } from "./types"

// DEFAULT is the normal case, so only a warning or an error earns a chip. A
// tool's error result is the agent's to read, so it is marked but not alarming.
export function LevelChip({
  level,
  returnedError = false,
  failure,
  chip,
}: {
  level: Observation["level"]
  returnedError?: boolean
  /** A failure's own class, which says more than its level. */
  failure?: string
  chip?: Observation["chip"]
}) {
  if (chip)
    return (
      <Chip tone={chip.tone} className="shrink-0 whitespace-nowrap">
        {chip.label}
      </Chip>
    )
  if (level === "WARNING")
    return <Chip tone="warning">{failure ?? "Warning"}</Chip>
  if (level === "ERROR") return <Chip tone="danger">Error</Chip>
  if (returnedError) return <Chip tone="neutral">Error result</Chip>
  return null
}
