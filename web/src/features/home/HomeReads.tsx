import { breakdownCut } from "@/features/home/breakdownCut"
import {
  useOperatorNeedsSetup,
  useOrganizationNeedsSetup,
} from "@/features/home/firstRunSetup"
import { useHomeAccount } from "@/features/home/overlayHomeAccount"
import { readRememberedPeriod } from "@/features/home/rememberedPeriod"
import { TOP_ROWS } from "@/features/home/teamHomeModel"
import {
  useIsOrganizationManager,
  useIsRoleSettled,
} from "@/features/organization/access"
import { useCurrentOwner } from "@/features/organization/attribution"
import {
  periodFromUrl,
  type SpendWindow,
  usageRange,
  windowOf,
} from "@/features/spend/period"
import { usePageClock } from "@/features/spend/usePageClock"
import { useSpend } from "@/features/spend/useSpend"
import { useTopModels } from "@/features/usage/useTopModels"
import { useKeys } from "@/shared/api/apiKeys"
import { useOwnSpendCeilings } from "@/shared/api/budgets"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { useSubagentSavings } from "@/shared/api/subagentSavings"
import { useTraceCount } from "@/shared/api/traces"
import {
  useWorkspaceBudgetDefaults,
  useWorkspaces,
} from "@/shared/api/workspaces"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"

/** What Activity opens on, for whichever of its two pages the caller gets. */
export default function HomeReads() {
  const isManager = useIsOrganizationManager()
  const isRoleSettled = useIsRoleSettled()
  const { answer } = useDeploymentOperator()
  const { selected } = useSelectedWorkspace()
  if (!isRoleSettled) return null
  return (
    <>
      {isManager ? (
        <TeamHomeReads />
      ) : selected ? (
        <MemberHomeReads workspaceId={selected.workspace_id} />
      ) : null}
      {answer === "not-operator" ? (
        <OrganizationSetupReads />
      ) : answer === "operator" ? (
        <OperatorSetupReads />
      ) : null}
    </>
  )
}

function useHomeWindow() {
  const [now] = usePageClock()
  const period = periodFromUrl(readRememberedPeriod() ?? "")
  return { now, window: windowOf(period, now) }
}

function useSavingsTile(
  window: SpendWindow,
  workspaceId?: string,
  userId?: string,
  isEnabled = true,
) {
  const hasSurface = useSurfaces()
  useSubagentSavings(
    {
      ...usageRange(window),
      bucket: window.bucket,
      workspace_id: workspaceId,
      user_id: userId,
    },
    isEnabled && hasSurface("subagent_savings"),
  )
}

function TeamHomeReads() {
  const { now, window } = useHomeWindow()
  const hasSessions = useSurfaces()("traces")
  useHomeAccount()
  const workspaces = useWorkspaces().data ?? []
  useSavingsTile(window)
  useTraceCount(
    {
      workspaceId: "",
      start: window.start,
      end: window.end || undefined,
      q: "",
    },
    hasSessions,
  )
  const spend = useSpend(window, { resetEndedAt: now })
  const cut = breakdownCut({
    chosen: undefined,
    roster: spend.reads.roster,
    isTeam: spend.people.filter((row) => row.isMember).length > 1,
  })
  useTopModels({
    rows: (cut === "people" ? spend.people : spend.keys).slice(0, TOP_ROWS),
    cut: cut === "people" ? "people" : "keys",
    window,
    workspaceId: "",
  })
  // The default limit under People is read once it knows which workspace.
  useWorkspaceBudgetDefaults(
    cut === "people" && workspaces.length === 1 ? workspaces[0].id : null,
  )
  return null
}

function MemberHomeReads({ workspaceId }: { workspaceId: string }) {
  const { now, window } = useHomeWindow()
  const hasSessions = useSurfaces()("traces")
  const me = useCurrentOwner().ownerId || undefined
  const spend = useSpend(window, {
    workspaceId,
    userId: me,
    isEnabled: me !== undefined,
    resetEndedAt: now,
  })
  useTopModels({
    rows: spend.keys,
    cut: "keys",
    window,
    workspaceId,
    userId: me,
  })
  useSavingsTile(window, workspaceId, me, me !== undefined)
  useKeys(workspaceId)
  useWorkspaceBudgetDefaults(workspaceId)
  useOwnSpendCeilings()
  useTraceCount(
    {
      workspaceId,
      start: window.start,
      end: window.end || undefined,
      q: "",
      userIds: me ? [me] : undefined,
    },
    hasSessions && me !== undefined,
  )
  return null
}

function OperatorSetupReads() {
  useOperatorNeedsSetup()
  return null
}

function OrganizationSetupReads() {
  useOrganizationNeedsSetup()
  return null
}
