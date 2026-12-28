import { type ReactNode, useState } from "react"
import { useIsOrganizationManager } from "@/features/organization/access"
import { memberLabel } from "@/features/organization/roles"
import { limitDialogCopy } from "@/features/spend/limitCopy"
import {
  type AppliedLimit,
  type LimitCeiling,
  type LimitTarget,
  limitsOnPerson,
  resetEndedPeriods,
} from "@/features/spend/limits"
import { SetLimitDialog } from "@/features/spend/SetLimitDialog"
import { useAllSpendCeilings, useOwnSpendCeilings } from "@/shared/api/budgets"
import {
  useOrganizationContext,
  useOrganizationMembers,
} from "@/shared/api/organizations"
import { formatUsdHeadline } from "@/shared/helpers/format"

/** The caps on the caller's spend. */
export interface OwnLimit {
  /** Their own, "$450 a month", or null where none is set. */
  label: string | null
  /** A workspace's, where that one is nearer: "$50 a month in Core". */
  nearer: string | null
  /** The gateway's own count of theirs, or null for one over anything but the calendar month. */
  monthly: { max: number; spent: number } | null
  /** Absent for someone who may not change it. */
  onEdit?: () => void
}

/** The page stays open while its agents spend. */
const SPEND_EVERY_MS = 60_000

const worded = (limit: AppliedLimit<LimitCeiling>) =>
  `${formatUsdHeadline(limit.max)} ${limit.per}`.trim()

/**
 * The caps on the caller's spend, and the dialog that changes their own.
 * Whoever runs the organization can set one; anyone else is told theirs, or
 * nothing where there is none.
 */
export function useOwnLimit(): {
  limit: OwnLimit | undefined
  dialog: ReactNode
} {
  const canSet = useIsOrganizationManager()
  const context = useOrganizationContext()
  const members = useOrganizationMembers()
  const all = useAllSpendCeilings(canSet, SPEND_EVERY_MS)
  const own = useOwnSpendCeilings(!canSet, SPEND_EVERY_MS)
  const [target, setTarget] = useState<LimitTarget>()

  const caller = members.data?.find(
    (one) =>
      one.organization_member_id === context.data?.organization_member_id,
  )
  const memberId = caller?.organization_member_id
  const { data: ceilings, dataUpdatedAt } = canSet ? all : own
  if (!memberId || !ceilings) return { limit: undefined, dialog: null }

  const { binding, own: theirs } = limitsOnPerson(
    resetEndedPeriods<LimitCeiling>(ceilings, dataUpdatedAt),
    caller,
  )
  const change = () =>
    setTarget({
      scope: "org_member",
      scopeId: memberId,
      name: memberLabel(caller),
      own: limitsOnPerson(all.data ?? [], caller).own,
    })
  return {
    limit:
      binding || canSet
        ? {
            label: theirs && worded(theirs),
            nearer:
              binding && binding !== theirs
                ? `${worded(binding)} ${binding.origin}`
                : null,
            // A workspace's counts what was spent there, and the page counts it all.
            monthly:
              theirs?.ceiling.reset_alignment === "calendar_month"
                ? { max: theirs.max, spent: theirs.spent }
                : null,
            onEdit: canSet ? change : undefined,
          }
        : undefined,
    dialog: target ? (
      <SetLimitDialog
        target={target}
        {...limitDialogCopy(target)}
        onClose={() => setTarget(undefined)}
      />
    ) : null,
  }
}
