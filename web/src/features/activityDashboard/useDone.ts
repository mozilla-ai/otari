import { useMemo } from "react"
import type { TraceActivityTools } from "@/client"
import { useCurrentOwner } from "@/features/organization/attribution"
import { useTraceActivityTools } from "@/shared/api/traces"
import { briefly } from "./done"
import type { Ledger } from "./ledger"
import type { SessionRow } from "./sessions"
import { startOfDay } from "./time"

export interface Done {
  isReading: boolean
  /** "14 edits, 212 commands", empty where no tool ran, or undefined where that is not known. */
  didOf: (row: SessionRow) => string | undefined
}

const dayKey = (workspace: string, session: string, time: number) =>
  `${workspace}:${session}:${startOfDay(time)}`

/** What each session did in tools, by day. */
export function doneByDay({ sessions, tools, runs }: TraceActivityTools) {
  const counts = new Map<string, Map<number, number>>()
  runs.session.forEach((session, i) => {
    const key = dayKey(
      sessions.workspace_id[session],
      sessions.id[session],
      runs.at[i],
    )
    const own = counts.get(key) ?? new Map<number, number>()
    own.set(runs.tool[i], (own.get(runs.tool[i]) ?? 0) + runs.count[i])
    counts.set(key, own)
  })
  return new Map(
    [...counts].map(([key, own]) => [key, briefly(tools, own)] as const),
  )
}

/** Read beside the page's own record, as it is only said of the days on screen. */
export function useDone(
  { activity: { sessions } }: Ledger,
  start: number,
  end: number,
): Done {
  const { data, isPending, isPlaceholderData } = useTraceActivityTools(
    useCurrentOwner().ownerId,
    start,
    end,
  )
  const done = useMemo(() => (data ? doneByDay(data) : null), [data])
  return {
    isReading: isPending || isPlaceholderData,
    didOf: (row) => {
      // Where there was too much to read, it can begin partway through the day.
      if (!data || startOfDay(row.start) < data.start) return undefined
      const { workspace_id, id } = sessions
      const did = done?.get(
        dayKey(workspace_id[row.session], id[row.session], row.start),
      )
      // A tool can have run since this was read.
      return did ?? (row.end <= data.end ? "" : undefined)
    },
  }
}
