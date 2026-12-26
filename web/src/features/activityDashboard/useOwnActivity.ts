import { useState } from "react"
import { useCurrentOwner } from "@/features/organization/attribution"
import { useTraceActivity } from "@/shared/api/traces"
import { useSurfaces } from "@/shared/hooks/useDeployment"

/** What the caller's own agents did, and whether they have none for Activity to show. */
export function useOwnActivity() {
  const hasSessions = useSurfaces()("traces")
  const owner = useCurrentOwner(hasSessions)
  // Home asks for the roster again as it mounts, which reads as pending once more.
  const [hasFailed, setHasFailed] = useState(false)
  if (owner.isFailed && !hasFailed) setHasFailed(true)
  const read = useTraceActivity(hasSessions ? owner.ownerId : "")
  const isNobody = !owner.ownerId && (hasFailed || !owner.isPending)
  return {
    read,
    isOthers: !hasSessions || isNobody || read.data?.work.at.length === 0,
  }
}
