import type { UsageEntry } from "@/client"
import { ExtraCost } from "@/features/traces/ExtraCost"

import { formatUSD, formatUSDLane, isCompactUSD } from "./activityModel"
import { LaneValue } from "./LaneValue"
import { costOverFirstChoice, firstChoiceLabel } from "./routingMove"

// A row's cost, and what it paid over its first choice's rates for the same
// tokens when it left that choice for a dearer one.
export function CostCell({ entry }: { entry: UsageEntry }) {
  const cost =
    entry.cost !== null && isCompactUSD(entry.cost) ? (
      <LaneValue
        display={formatUSDLane(entry.cost)}
        exact={formatUSD(entry.cost)}
      />
    ) : (
      formatUSD(entry.cost)
    )
  const delta = entry.routing_move ? costOverFirstChoice(entry) : null
  if (delta === null) return cost
  return (
    <span className="inline-flex items-baseline gap-1.5">
      {cost}
      <ExtraCost value={delta} firstChoice={firstChoiceLabel(entry)} />
    </span>
  )
}
