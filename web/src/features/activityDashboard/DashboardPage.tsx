import { useState } from "react"
import type { TraceActivity } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageError } from "@/design-system/feedback/PageError"
import { FirstRunStrip } from "@/features/home/FirstRunStrip"
import { Home } from "@/features/home/Home"
import { useGatewayUnreachable } from "@/shared/api/deployment"
import { type Arrival, newArrival } from "./arrival"
import { Dashboard } from "./Dashboard"
import { DashboardLoading } from "./DashboardLoading"
import { clock } from "./time"
import { useOwnActivity } from "./useOwnActivity"
import { useOwnLimit } from "./useOwnLimit"

/**
 * The page the product opens on: what the caller's own agents did. Someone who
 * runs none has the spend they can see instead.
 */
export function DashboardPage() {
  const { read, isOthers } = useOwnActivity()
  // The page draws itself in only for somebody who has been waiting for it.
  const [arrival] = useState(() => (read.data ? null : newArrival()))
  if (isOthers) return <Home />
  if (read.data) {
    return (
      <Own
        activity={read.data}
        arrival={arrival}
        staleSince={read.isRefetchError ? read.dataUpdatedAt : undefined}
      />
    )
  }
  if (read.isError) {
    return (
      <PageError
        error={read.error}
        action={<Button onPress={() => void read.refetch()}>Try again</Button>}
      />
    )
  }
  return <Waiting />
}

function Waiting() {
  // Asked for meanwhile, so the limit is there when the figures are.
  useOwnLimit()
  return <DashboardLoading />
}

function Own({
  activity,
  arrival,
  staleSince,
}: {
  activity: TraceActivity
  arrival: Arrival | null
  /** The last answer, where asking again has failed since. */
  staleSince?: number
}) {
  // The whole gateway being away has a band of its own over every page.
  const isAway = useGatewayUnreachable()
  const { limit, dialog } = useOwnLimit()
  return (
    <>
      <Dashboard
        activity={activity}
        arrival={arrival}
        notice={
          <>
            {staleSince && !isAway ? (
              <InfoBanner tone="warning">
                Nothing newer than {clock(staleSince)} could be read. Otari
                keeps trying.
              </InfoBanner>
            ) : null}
            <FirstRunStrip />
          </>
        }
        limit={limit}
      />
      {dialog}
    </>
  )
}
