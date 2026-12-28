import { Chip } from "@/design-system/indicators/Chip"

import type { Observation } from "./types"

// A request that fell back is marked on its own row; a request a session pin
// or the ranker sent past the first choice is marked on the call itself.
export function RoutingChip({ obs }: { obs: Observation }) {
  if (obs.fellBack) return <Chip tone="warning">Fallback</Chip>
  if (obs.routing?.move === "pinned") return <Chip tone="info">Pinned</Chip>
  if (obs.routing?.move === "routed") return <Chip tone="info">Routed</Chip>
  return null
}
