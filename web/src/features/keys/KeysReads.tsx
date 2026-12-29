import { useState } from "react"
import { useKeyBudgets } from "@/features/keys/KeyBudgetField"
import { windowOf } from "@/features/spend/period"
import { useKeys } from "@/shared/api/apiKeys"
import {
  useDeploymentOperator,
  useOrganizationMembers,
} from "@/shared/api/organizations"
import { useUsageSummary } from "@/shared/api/usage"
import { useWorkspaces } from "@/shared/api/workspaces"
import { useNarrowingWorkspace } from "@/shared/hooks/SelectedWorkspace"

/** What API keys opens on: the workspace's keys, their caps and the month's spend. */
export default function KeysReads() {
  const [now] = useState(() => Date.now())
  const { isOperator } = useDeploymentOperator()
  const workspaceId = useNarrowingWorkspace()
  useKeys(workspaceId || undefined, workspaceId !== null)
  useKeyBudgets(isOperator)
  useOrganizationMembers()
  useWorkspaces()
  useUsageSummary({ start_date: windowOf("month", now).start }, "day", [
    "api_key",
  ])
  return null
}
