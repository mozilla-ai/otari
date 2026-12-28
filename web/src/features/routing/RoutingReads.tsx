import { useRoutingRows } from "@/features/routing/useRoutingRows"
import { useAutomaticFallbacks } from "@/shared/api/routing"
import { useNarrowingWorkspace } from "@/shared/hooks/SelectedWorkspace"

/** What Routing opens on. */
export default function RoutingReads() {
  useRoutingRows()
  useAutomaticFallbacks(useNarrowingWorkspace())
  return null
}
