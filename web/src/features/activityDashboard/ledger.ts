import type { TraceActivity } from "@/client"
import { agentName, type Lane, lanesOf, shortNames } from "./lanes"
import { type Period, timeAt } from "./period"
import { DAY, QUARTER } from "./time"

/**
 * What was read, with the lane of every row. A row is what one session did in a
 * quarter of an hour with one model on one branch.
 */
export interface Ledger {
  activity: TraceActivity
  models: Lane[]
  agents: Lane[]
  modelOf: Int16Array
  agentOf: Int16Array
}

export interface Picks {
  model: number
  agent: number
}

export function ledgerOf(activity: TraceActivity): Ledger {
  const { sessions, work } = activity
  const ids = activity.models.map((one) => one.id)
  const short = shortNames(ids)
  const models = lanesOf(
    ids.map((id) => ({ id, name: short.get(id) ?? id })),
    work.model,
    work.cost,
  )
  const harnesses = [...new Set(sessions.harness.map((one) => one ?? ""))]
  const agents = lanesOf(
    harnesses.map((id) => ({ id, name: agentName(id) })),
    work.session.map((row) => harnesses.indexOf(sessions.harness[row] ?? "")),
    work.cost,
  )
  return {
    activity,
    models: models.lanes,
    agents: agents.lanes,
    modelOf: models.laneOf,
    agentOf: agents.laneOf,
  }
}

/** The rows a filter leaves, oldest first. */
export function picked(
  { modelOf, agentOf }: Ledger,
  { model, agent }: Picks,
): Int32Array {
  const rows: number[] = []
  for (let i = 0; i < modelOf.length; i++) {
    if (model >= 0 && modelOf[i] !== model) continue
    if (agent >= 0 && agentOf[i] !== agent) continue
    rows.push(i)
  }
  return Int32Array.from(rows)
}

/** A running total, to ask what was spent between any two instants. */
export interface Running {
  /** From when every call is known: a session can have begun before the window. */
  from: number
  at: Float64Array
  sum: Float64Array
}

export function runningOf(
  { activity: { start, work } }: Ledger,
  rows: Int32Array,
): Running {
  const at = new Float64Array(rows.length)
  const sum = new Float64Array(rows.length + 1)
  rows.forEach((row, i) => {
    at[i] = work.at[row]
    sum[i + 1] = sum[i] + work.cost[row]
  })
  const first = at[0] ?? start
  // What a row cost is spread over its whole quarter, so the first one's is counted from there.
  const from = first < start ? start : Math.floor(first / QUARTER) * QUARTER
  return { from, at, sum }
}

/** How many are before an instant. */
function countBefore(at: Float64Array, time: number): number {
  let low = 0
  let high = at.length
  while (low < high) {
    const middle = (low + high) >> 1
    if (at[middle] < time) low = middle + 1
    else high = middle
  }
  return low
}

/** A row says what a quarter of an hour came to, so within one it is spent evenly. */
function spentBy({ at, sum }: Running, time: number): number {
  const quarter = Math.floor(time / QUARTER) * QUARTER
  const before = sum[countBefore(at, quarter)]
  const within = sum[countBefore(at, quarter + QUARTER)] - before
  return before + (within * (time - quarter)) / QUARTER
}

export const spentIn = (run: Running, start: number, end: number) =>
  spentBy(run, end) - spentBy(run, start)

const WEEK = 7 * DAY
const WEEKS = 4

/** What the hours from `start` to `end` usually cost: the same hours of the last four weeks. */
function usually(run: Running, start: number, end: number, now: number) {
  let sum = 0
  let weeks = 0
  for (
    let back = WEEK;
    weeks < WEEKS && start - back >= run.from;
    back += WEEK
  ) {
    if (end - back > now) continue
    sum += spentIn(run, start - back, end - back)
    weeks++
  }
  if (weeks) return sum / weeks
  const held = Math.max(DAY, now - run.from)
  const spent = run.sum[run.sum.length - 1] - spentBy(run, run.from)
  return (spent / held) * (end - start)
}

/** From now to `end`, a day at a time: when, and how much more will have been spent by then. */
export function aheadOf(run: Running, now: number, end: number, step: number) {
  const points: { at: number; more: number }[] = [{ at: now, more: 0 }]
  let at = now
  let more = 0
  while (at < end) {
    const next = Math.min(end, at + step)
    more += usually(run, at, next, now)
    at = next
    points.push({ at, more })
  }
  return points
}

/** When `amount` more will have been spent, or undefined where that is beyond the points. */
export function whenSpent(
  points: { at: number; more: number }[],
  amount: number,
): number | undefined {
  const next = points.findIndex((one) => one.more >= amount)
  if (next < 0) return undefined
  if (next === 0) return points[0].at
  const [from, to] = [points[next - 1], points[next]]
  const share = (amount - from.more) / (to.more - from.more || 1)
  return from.at + share * (to.at - from.at)
}

export interface Bin {
  cost: number
  calls: number
  cached: number
  fresh: number
  output: number
  /** Milliseconds a model was at work. */
  time: number
  /** How long each call that did not fail took, in tenths of a second, the quickest first. */
  took: Float64Array
  failed: number
  /** Cost by model lane. */
  byModel: Map<number, number>
}

/** The server counts how long a call took in tenths of a second. */
const TENTH = 100

/** Everything that ran from `start` to `end`. */
export function binOf(
  { activity: { work }, modelOf }: Ledger,
  rows: Int32Array,
  at: Float64Array,
  start: number,
  end: number,
): Bin {
  const bin: Bin = {
    cost: 0,
    calls: 0,
    cached: 0,
    fresh: 0,
    output: 0,
    time: 0,
    took: new Float64Array(),
    failed: 0,
    byModel: new Map(),
  }
  const lengths: number[][] = []
  const last = countBefore(at, end)
  for (let i = countBefore(at, start); i < last; i++) {
    const row = rows[i]
    const cost = work.cost[row]
    bin.cost += cost
    bin.calls += work.took[row].length + work.failed[row]
    bin.cached += work.cache_read[row]
    bin.fresh += Math.max(0, work.tokens_in[row] - work.cache_read[row])
    bin.output += work.tokens_out[row]
    bin.time += work.ms[row]
    bin.failed += work.failed[row]
    lengths.push(work.took[row])
    const lane = modelOf[row]
    bin.byModel.set(lane, (bin.byModel.get(lane) ?? 0) + cost)
  }
  bin.took = Float64Array.from(lengths.flat()).sort()
  return bin
}

/** How long the slowest tenth of a stretch's calls took, in milliseconds. */
export interface Slowest {
  whole: number
  /** Of that, what each bin had. */
  bins: number[]
}

/** The tenth is of the whole stretch, so a day of quick calls has none of it. */
export function slowestOf({ took }: Bin, bins: Bin[]): Slowest {
  const count = Math.floor(took.length / 10)
  if (!count) return { whole: 0, bins: bins.map(() => 0) }
  const cut = took[took.length - count]
  const above = took.length - 1 - took.lastIndexOf(cut)
  const level = took.lastIndexOf(cut) - took.indexOf(cut) + 1
  // Calls as long as the last one let in share what room is left.
  const share = (count - above) / level
  const slow = bins.map((bin) => {
    let sum = 0
    for (let i = bin.took.length - 1; i >= 0 && bin.took[i] >= cut; i--)
      sum += bin.took[i] * (bin.took[i] === cut ? share : 1)
    return Math.min(bin.time, sum * TENTH)
  })
  return { whole: slow.reduce((sum, one) => sum + one, 0), bins: slow }
}

export const newTokens = ({ fresh, output }: Bin) => fresh + output
export const allTokens = (bin: Bin) => bin.cached + newTokens(bin)

export function binsOf(
  ledger: Ledger,
  rows: Int32Array,
  { at }: Running,
  { edges }: Period,
  now: number,
): Bin[] {
  return edges
    .slice(0, -1)
    .flatMap((start, i) =>
      start > now
        ? []
        : [binOf(ledger, rows, at, start, Math.min(edges[i + 1], now + 1))],
    )
}

/** The running total over a stretch, `per` points to a bin, up to `end`. */
export function curveOf(
  run: Running,
  edges: number[],
  end: number,
  per: number,
): [place: number, total: number][] {
  const points: [number, number][] = [[0, 0]]
  for (let i = 1; i <= (edges.length - 1) * per; i++) {
    const at = timeAt(edges, i / per)
    if (at >= end) break
    points.push([i / per, spentIn(run, edges[0], at)])
  }
  return points
}

export interface Share {
  lane: number
  cost: number
  tokens: number
  failed: number
}

export function sharesOf(
  { activity: { work } }: Ledger,
  laneOf: Int16Array,
  rows: Int32Array,
  start: number,
  end: number,
): Share[] {
  const shares = new Map<number, Share>()
  for (const row of rows) {
    if (work.at[row] < start || work.at[row] >= end) continue
    const lane = laneOf[row]
    const share = shares.get(lane) ?? { lane, cost: 0, tokens: 0, failed: 0 }
    shares.set(lane, share)
    share.cost += work.cost[row]
    share.tokens += work.tokens_in[row] + work.tokens_out[row]
    share.failed += work.failed[row]
  }
  return [...shares.values()].sort(
    (a, b) => b.cost - a.cost || b.tokens - a.tokens,
  )
}
