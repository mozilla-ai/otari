import { useNavigate } from "@tanstack/react-router"
import { useState } from "react"

import type { RemoteRunner, RemoteSession } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { SettingsGroup } from "@/design-system/layout/SettingsGroup"
import { useRemoteRunners, useRemoteSessions } from "@/shared/api/remote"
import { formatDateTimeMinutes } from "@/shared/helpers/format"
import { StartSessionDialog } from "./StartSessionDialog"
import { STATE_DOTS, STATE_LABELS } from "./sessionEvents"

const REACHABILITY: Record<
  RemoteRunner["reachability"],
  { label: string; dot: string }
> = {
  online: { label: "Online", dot: "bg-success" },
  stale: { label: "Not reporting", dot: "bg-warning" },
  offline: { label: "Offline", dot: "bg-text-subtle" },
}

function Status({ label, dot }: { label: string; dot: string }) {
  return (
    <span className="flex items-center gap-2 text-mono-caption">
      <Dot className={dot} />
      {label}
    </span>
  )
}

function runnerLabel(
  runners: readonly RemoteRunner[] | undefined,
  id: string,
): string {
  return runners?.find((runner) => runner.id === id)?.label ?? id
}

export function RemotePage() {
  const navigate = useNavigate()
  const sessions = useRemoteSessions()
  const runners = useRemoteRunners()
  const [isStarting, setStarting] = useState(false)
  // Bumped on every open, so each open starts from the runners as they are then.
  const [openCount, setOpenCount] = useState(0)
  const canStart = (runners.data ?? []).some(
    (runner) => runner.reachability === "online",
  )
  const openSession = (sessionId: string) =>
    void navigate({ to: "/remote/$sessionId", params: { sessionId } })

  const sessionColumns: DataTableColumn<RemoteSession>[] = [
    {
      id: "project",
      header: "Project",
      isRowHeader: true,
      cell: (row) => row.project_id,
    },
    {
      id: "agent",
      header: "Agent",
      cell: (row) => (row.model ? `${row.agent} · ${row.model}` : row.agent),
    },
    {
      id: "state",
      header: "State",
      cell: (row) => (
        <Status label={STATE_LABELS[row.state]} dot={STATE_DOTS[row.state]} />
      ),
    },
    {
      id: "runner",
      header: "Runner",
      cell: (row) => runnerLabel(runners.data, row.runner_id),
    },
    {
      id: "updated",
      header: "Last activity",
      cell: (row) => formatDateTimeMinutes(row.updated_at),
    },
  ]

  const runnerColumns: DataTableColumn<RemoteRunner>[] = [
    {
      id: "label",
      header: "Runner",
      isRowHeader: true,
      cell: (row) => row.label,
    },
    {
      id: "reachability",
      header: "Status",
      cell: (row) => <Status {...REACHABILITY[row.reachability]} />,
    },
    {
      id: "projects",
      header: "Projects",
      cell: (row) => row.projects.join(", "),
    },
    {
      id: "agents",
      header: "Agents",
      cell: (row) => row.agents.map((agent) => agent.label).join(", "),
    },
  ]

  return (
    <div className="flex flex-col gap-10 pb-10">
      <PageIntro title="Remote" />
      <ErrorBanner error={sessions.error ?? runners.error} />

      <SettingsGroup
        title="Sessions"
        count={sessions.data?.length}
        description="Coding agents running on your runners. Only you can see or drive them."
        action={
          <Button
            variant="primary"
            className="min-h-11 md:min-h-9"
            isDisabled={!canStart}
            onPress={() => {
              setOpenCount((count) => count + 1)
              setStarting(true)
            }}
          >
            Start session
          </Button>
        }
      >
        <DataTable
          ariaLabel="Remote sessions"
          mobileLayout="cards"
          columns={sessionColumns}
          rows={sessions.data ?? []}
          getRowKey={(row) => row.id}
          onRowAction={openSession}
          isLoading={sessions.isPending}
          emptyContent="No sessions yet. Start one here, or from a terminal with otari remote start."
        />
      </SettingsGroup>

      <SettingsGroup
        title="Runners"
        count={runners.data?.length}
        description="Machines connected with otari runner start, and the projects and agents each offers."
      >
        <DataTable
          ariaLabel="Remote runners"
          mobileLayout="cards"
          columns={runnerColumns}
          rows={runners.data ?? []}
          getRowKey={(row) => row.id}
          isLoading={runners.isPending}
          emptyContent="No runners yet. Connect one with otari runner start."
        />
      </SettingsGroup>

      <StartSessionDialog
        key={openCount}
        isOpen={isStarting}
        onOpenChange={setStarting}
        runners={runners.data ?? []}
        onStarted={(session) => {
          setStarting(false)
          openSession(session.id)
        }}
      />
    </div>
  )
}
