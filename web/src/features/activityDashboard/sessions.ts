import type { Ledger } from "./ledger"
import { startOfDay } from "./time"

/** What one session did on one day, so a day's rows add up to the day. */
export interface SessionRow {
  key: string
  session: number
  start: number
  end: number
  /** Where most of it was spent, or empty where nothing said. */
  repo: string
  branch: string
  /** What the session is called, where it said. */
  name: string
  agent: number
  /** Model lanes, dearest first. */
  models: number[]
  tokens: number
  calls: number
  failed: number
  cost: number
  /** Cost by model lane. */
  byModel: Map<number, number>
  /** Tokens by model lane. */
  tokensByModel: Map<number, number>
}

export interface SessionDay {
  day: number
  rows: SessionRow[]
  tokens: number
  failed: number
  cost: number
}

/** Everybody works on these, and `HEAD` is what git says when on no branch. */
const SHARED = new Set(["main", "master", "HEAD"])

const heaviest = (weights: Map<number, number>) =>
  [...weights].sort((a, b) => b[1] - a[1]).map(([one]) => one)

const add = (to: Map<number, number>, key: number, value: number) =>
  to.set(key, (to.get(key) ?? 0) + value)

const sumOf = (rows: SessionRow[], of: (row: SessionRow) => number) =>
  rows.reduce((sum, row) => sum + of(row), 0)

/** What each session did in each part of a stretch, by part, parts being told apart by `partOf`. */
function sessionsBy(
  { activity, modelOf, agentOf }: Ledger,
  rows: Int32Array,
  start: number,
  end: number,
  partOf: (time: number) => number,
): Map<number, SessionRow[]> {
  const { work, tasks, sessions } = activity
  const drafts = new Map<
    string,
    { part: number; row: SessionRow; tasks: Map<number, number> }
  >()
  for (const one of rows) {
    const at = work.at[one]
    if (at < start || at >= end) continue
    const session = work.session[one]
    const part = partOf(at)
    const key = `${part}:${session}`
    let draft = drafts.get(key)
    if (!draft) {
      draft = {
        part,
        row: {
          key,
          session,
          start: at,
          end: at,
          repo: "",
          branch: "",
          name: sessions.name[session] ?? "",
          agent: agentOf[one],
          models: [],
          tokens: 0,
          calls: 0,
          failed: 0,
          cost: 0,
          byModel: new Map(),
          tokensByModel: new Map(),
        },
        tasks: new Map(),
      }
      drafts.set(key, draft)
    }
    const { row } = draft
    row.end = Math.max(row.end, work.until[one])
    const tokens = work.tokens_in[one] + work.tokens_out[one]
    row.tokens += tokens
    add(row.tokensByModel, modelOf[one], tokens)
    row.cost += work.cost[one]
    row.calls += work.took[one].length + work.failed[one]
    row.failed += work.failed[one]
    add(row.byModel, modelOf[one], work.cost[one])
    if (work.task[one] >= 0) add(draft.tasks, work.task[one], work.cost[one])
  }
  const parts = new Map<number, SessionRow[]>()
  for (const { part, row, tasks: worked } of drafts.values()) {
    row.models = heaviest(row.byModel)
    const task = tasks[heaviest(worked)[0]]
    if (task) {
      row.repo = task.repo.split("/").at(-1) ?? task.repo
      row.branch = SHARED.has(task.branch) ? "" : task.branch
    }
    const held = parts.get(part)
    if (held) held.push(row)
    else parts.set(part, [row])
  }
  return parts
}

/** The sessions of each bin that has begun. */
export function sessionBins(
  ledger: Ledger,
  rows: Int32Array,
  edges: number[],
  now: number,
): SessionRow[][] {
  let bin = 0
  // Rows come oldest first, so the bin only ever moves on.
  const parts = sessionsBy(ledger, rows, edges[0], now + 1, (at) => {
    while (at >= edges[bin + 1] && bin < edges.length - 2) bin++
    return bin
  })
  return edges
    .slice(0, -1)
    .flatMap((start, i) => (start > now ? [] : [parts.get(i) ?? []]))
}

/** Latest day first, and within it the session begun last. */
export function sessionDays(
  ledger: Ledger,
  rows: Int32Array,
  start: number,
  end: number,
): SessionDay[] {
  return [...sessionsBy(ledger, rows, start, end, startOfDay)]
    .sort((a, b) => b[0] - a[0])
    .map(([day, own]) => ({
      day,
      rows: own.sort((a, b) => b.start - a.start),
      tokens: sumOf(own, (row) => row.tokens),
      failed: sumOf(own, (row) => row.failed),
      cost: sumOf(own, (row) => row.cost),
    }))
}

/** What a session is known by, and what tells it from others of that name. */
export function nameOf(
  { repo, branch, name, agent }: SessionRow,
  { agents }: Ledger,
): [title: string, more: string] {
  if (repo) return [repo, branch || name]
  return [name || agents[agent]?.name || "Session", ""]
}

/** Where a session opens in Traces. */
export const traceOf = (
  { session }: SessionRow,
  { activity: { sessions } }: Ledger,
) => ({
  peek: sessions.id[session],
  peek_workspace: sessions.workspace_id[session],
})
