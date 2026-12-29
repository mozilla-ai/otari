import type { TraceActivity, TraceActivityTools } from "@/client"

/** A Wednesday morning in local time, well away from any clock change. */
export const T0 = new Date(2026, 5, 10, 9, 0).getTime()

interface Call {
  at: number
  ms?: number
  model?: string
  /** `owner/repo@branch`. */
  task?: string
  cost?: number
  in?: number
  out?: number
  read?: number
  failed?: boolean
  /** An attempt that another one made good: it took time and cost, and counts as no call. */
  recovered?: boolean
}

export interface ActivityInput {
  sessions?: {
    id: string
    name?: string
    harness?: string | null
    workspace?: string
    calls: Call[]
  }[]
  start?: number
  end?: number
  organization?: string
}

function table() {
  const keys: string[] = []
  return {
    keys,
    of(key: string) {
      const known = keys.indexOf(key)
      return known >= 0 ? known : keys.push(key) - 1
    },
  }
}

/** What the traces API answers for these sessions, each call in a row of its own. */
export function testActivity({
  sessions = [],
  start,
  end,
  organization,
}: ActivityInput = {}): TraceActivity {
  const models = table()
  const tasks = table()
  const calls = sessions
    .flatMap((one, session) => one.calls.map((call) => ({ ...call, session })))
    .sort((a, b) => a.at - b.at)
  const lasting = ({ ms = 1000 }: Call) => ms
  const model = calls.map((call) => models.of(call.model ?? "opus"))
  const task = calls.map((call) => (call.task ? tasks.of(call.task) : -1))
  return {
    organization_id: organization ?? null,
    start: start ?? calls[0]?.at ?? T0,
    end: end ?? Math.max(T0, ...calls.map((call) => call.at + lasting(call))),
    models: models.keys.map((id) => ({ id, provider: null })),
    tasks: tasks.keys.map((key) => {
      const [repo, branch] = key.split("@")
      return { repo, branch }
    }),
    sessions: {
      id: sessions.map((one) => one.id),
      workspace_id: sessions.map((one) => one.workspace ?? "main"),
      name: sessions.map((one) => one.name ?? null),
      harness: sessions.map((one) =>
        one.harness === undefined ? "claude-code" : one.harness,
      ),
    },
    work: {
      session: calls.map((call) => call.session),
      at: calls.map((call) => call.at),
      until: calls.map((call) => call.at + lasting(call)),
      model,
      task,
      took: calls.map((call) =>
        call.failed || call.recovered ? [] : [lasting(call) / 100],
      ),
      failed: calls.map((call) => (call.failed ? 1 : 0)),
      ms: calls.map(lasting),
      tokens_in: calls.map((call) => call.in ?? 100),
      tokens_out: calls.map((call) => call.out ?? 10),
      cache_read: calls.map((call) => call.read ?? 0),
      cost: calls.map((call) => call.cost ?? 0),
    },
  }
}

interface ToolRun {
  session: string
  workspace?: string
  tool: string
  at: number
  count?: number
}

/** What the traces API answers for the tools these sessions ran. */
export function testTools(
  all: ToolRun[] = [],
  start = 0,
  end = Date.now(),
): TraceActivityTools {
  const tools = table()
  const sessions = table()
  const session = all.map(({ session, workspace = "main" }) =>
    sessions.of(`${workspace}/${session}`),
  )
  const tool = all.map(({ tool }) => tools.of(tool))
  return {
    organization_id: null,
    start,
    end,
    tools: tools.keys.map((name) => ({ name, server: null })),
    sessions: {
      id: sessions.keys.map((key) => key.split("/")[1]),
      workspace_id: sessions.keys.map((key) => key.split("/")[0]),
    },
    runs: {
      session,
      tool,
      at: all.map(({ at }) => at),
      count: all.map(({ count = 1 }) => count),
    },
  }
}
