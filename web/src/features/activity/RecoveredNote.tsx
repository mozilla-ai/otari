import { FiInfo } from "react-icons/fi"

import type { UsageEntry } from "@/client"
import { useRequestGroups } from "@/shared/api/usage"
import { providerDisplayName } from "@/shared/helpers/providers"
import { findPricingSelector, formatUSD } from "./activityModel"

// Usage records the provider answer before the gateway finishes the request.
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
    <div className="flex items-start gap-3 bg-info-subtle px-4 py-3">
      <FiInfo aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-info" />
      <div className="flex min-w-0 flex-col gap-1 text-sm text-foreground">
        <span className="text-emphasis">
          {name} answered the fallback attempt{cost}
        </span>
        <p className="max-w-prose">
          Check what your client received before retrying.
        </p>
      </div>
    </div>
  )
}
