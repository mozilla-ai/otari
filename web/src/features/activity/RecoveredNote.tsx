import { FiCheckCircle } from "react-icons/fi"

import type { UsageEntry } from "@/client"
import { useRequestGroups } from "@/shared/api/usage"
import { providerDisplayName } from "@/shared/helpers/providers"
import { findPricingSelector, formatUSD } from "./activityModel"

// A failed attempt that a later one recovered. The provider's text often says to
// retry, which the caller has no reason to do, so this says what answered first.
// Nothing shows until the group's served row is on hand: an absorbed attempt can
// also sit in a request that ended in an error.
export function RecoveredNote({ entry }: { entry: UsageEntry }) {
  const groupId = entry.request_group_id
  const group = useRequestGroups(groupId ? [groupId] : [])
  const served = group.data?.find(
    (row) => row.request_group_id === groupId && row.status === "success",
  )
  if (!served) return null
  const name = served.provider
    ? providerDisplayName(served.provider)
    : findPricingSelector(served)
  const cost = served.cost === null ? "" : ` for ${formatUSD(served.cost)}`
  return (
    <div className="flex items-start gap-3 bg-success-subtle px-4 py-3">
      <FiCheckCircle
        aria-hidden="true"
        className="mt-0.5 size-4 shrink-0 text-success"
      />
      <div className="flex min-w-0 flex-col gap-1 text-sm text-foreground">
        <span className="text-emphasis">
          Recovered: {name} answered{cost}
        </span>
        <p className="max-w-prose">
          No need to resend. This attempt was not charged.
        </p>
      </div>
    </div>
  )
}
