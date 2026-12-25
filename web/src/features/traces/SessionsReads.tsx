import { useState } from "react"
import { readRememberedRange } from "@/features/observe/rememberedRange"
import { DEFAULT_PAGE_SIZE } from "@/features/traces/sessionsModel"
import { useTeamUsers } from "@/features/users/teamUsers"
import { useOrganizationContext } from "@/shared/api/organizations"
import {
  type TraceFilters,
  useBreakGlassLog,
  useTraceContentPolicy,
  useTraceCount,
  useTraceSeries,
  useTraces,
} from "@/shared/api/traces"
import { useWorkspaces } from "@/shared/api/workspaces"
import {
  ACTIVITY_DEFAULT_KEY,
  findPreset,
  SESSION_PRESETS,
} from "@/shared/helpers/timeRange"
import { useNarrowingWorkspace } from "@/shared/hooks/SelectedWorkspace"

const MINUTE_MS = 60_000

/** What Traces opens on: the first page of the remembered range. */
export default function SessionsReads() {
  const workspaceId = useNarrowingWorkspace()
  const isOwner = useOrganizationContext().data?.role === "owner"
  useWorkspaces()
  useTraceContentPolicy()
  useTeamUsers()
  if (workspaceId === null) return null
  return (
    <>
      <ListReads workspaceId={workspaceId} />
      {isOwner ? <BreakGlassReads /> : null}
    </>
  )
}

function ListReads({ workspaceId }: { workspaceId: string }) {
  const [now] = useState(() => Date.now())
  const preset = findPreset(
    SESSION_PRESETS,
    readRememberedRange("sessions") ?? ACTIVITY_DEFAULT_KEY,
  )
  const seconds = preset?.seconds ?? null
  const filters: TraceFilters = {
    workspaceId,
    q: "",
    userIds: [],
    apiKeyIds: [],
    models: [],
    hasError: "",
    start:
      seconds === null
        ? ""
        : new Date(
            Math.floor((now - seconds * 1000) / MINUTE_MS) * MINUTE_MS,
          ).toISOString(),
  }
  useTraces(filters, 0, DEFAULT_PAGE_SIZE)
  useTraceCount(filters)
  useTraceSeries(filters, preset?.bucket ?? "hour")
  return null
}

function BreakGlassReads() {
  useBreakGlassLog()
  return null
}
