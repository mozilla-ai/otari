import { REST } from "./lanes"
import type { SessionRow } from "./sessions"

/** Under this a block could be neither seen nor pressed. */
const LEAST = 3
/** From this a session stands apart from the next at rest. */
const APART = 8
/** Under this a model has no band of its own on a day. */
const BAND = 5
/** The models with a color of their own. */
const OWN = Array.from({ length: REST }, (_, lane) => lane)

/** One session in a bar, or all those too small for a block of their own. */
export interface Block {
  rows: SessionRow[]
  cost: number
  /** Pixels over the foot. */
  from: number
  to: number
  /** Pixels of the page showing under the next block. */
  gap: number
  /** The model it is colored by, or `REST` for the others together. */
  lane: number
  /** The models counted in it. */
  counts: ReadonlySet<number>
}

type Part = { row: SessionRow; cost: number }

/** Parts one on the other, dearest at the foot, the small ones together on top. */
function stack(parts: Part[], tall: number, lane: number, counts: Set<number>) {
  const sorted = parts
    .filter((part) => part.cost > 0)
    .sort((a, b) => b.cost - a.cost)
  const total = sorted.reduce((sum, { cost }) => sum + cost, 0)
  const blocks: Block[] = []
  let sum = 0
  let from = 0
  for (const [i, { row, cost }] of sorted.entries()) {
    const to = Math.round(((sum + cost) / total) * tall)
    if (to - from < LEAST && i < sorted.length - 1) {
      const rows = sorted.slice(i).map((part) => part.row)
      blocks.push({
        rows,
        cost: total - sum,
        from,
        to: tall,
        gap: 0,
        lane,
        counts,
      })
      break
    }
    blocks.push({ rows: [row], cost, from, to, gap: 0, lane, counts })
    sum += cost
    from = to
  }
  return blocks.filter((block) => block.to > block.from)
}

/** A session big enough to stand free of what is next to it, itself no sliver. */
const isApart = ({ rows, from, to }: Block, beside: Block) =>
  rows.length === 1 && to - from >= APART && beside.to - beside.from >= LEAST

/** A band a model, in the order of the list beside the graph. */
function byModel(rows: SessionRow[], tall: number, isCut: boolean): Block[] {
  const costs = new Map<number, number>()
  for (const row of rows) {
    for (const [lane, cost] of row.byModel) {
      costs.set(lane, (costs.get(lane) ?? 0) + cost)
    }
  }
  const total = [...costs.values()].reduce((sum, cost) => sum + cost, 0)
  const pixels = (cost: number) => (cost / total) * tall
  const own = OWN.filter((lane) => pixels(costs.get(lane) ?? 0) >= BAND)
  const folded = [...costs.keys()].filter((lane) => !own.includes(lane))
  const bands = own.map((lane) => ({ lane, counts: new Set([lane]) }))
  const over = folded.reduce((sum, lane) => sum + (costs.get(lane) ?? 0), 0)
  if (over > 0 && (own.length === 0 || pixels(over) >= LEAST)) {
    bands.push({ lane: REST, counts: new Set(folded) })
  }
  const costOf = (counts: Set<number>) =>
    [...counts].reduce((sum, lane) => sum + (costs.get(lane) ?? 0), 0)
  const shown = bands.reduce((sum, { counts }) => sum + costOf(counts), 0)
  let sum = 0
  let foot = 0
  const blocks = bands.flatMap(({ lane, counts }) => {
    sum += costOf(counts)
    const top = Math.round((sum / shown) * tall)
    const parts = rows.map((row) => ({ row, cost: costIn(row, counts) }))
    const held = stack(parts, top - foot, lane, counts).map((one) => ({
      ...one,
      from: one.from + foot,
      to: one.to + foot,
    }))
    foot = top
    return held
  })
  return blocks.map((block, i) => {
    const next = blocks[i + 1]
    const isEdge = next && (next.lane !== block.lane || isApart(block, next))
    // A block keeps a pixel at least, whatever shows under the next.
    const gap = isCut && isEdge ? Math.min(1, block.to - block.from - 1) : 0
    return { ...block, gap }
  })
}

const costIn = (row: SessionRow, counts: ReadonlySet<number>) =>
  [...counts].reduce((sum, lane) => sum + (row.byModel.get(lane) ?? 0), 0)

/** What one model cost of a block. */
export const costOfLane = ({ rows, counts }: Block, lane: number) =>
  counts.has(lane)
    ? rows.reduce((sum, row) => sum + (row.byModel.get(lane) ?? 0), 0)
    : 0

/** A bar cut into its models, and each into its sessions. Without `isCut` it shows as one piece, still pressed by session. */
export function pileOf(
  sessions: SessionRow[],
  height: number,
  isCut: boolean,
): Block[] {
  if (!sessions.some((row) => row.cost > 0)) return []
  const tall = Math.max(1, Math.round(height))
  return byModel(sessions, tall, isCut)
}

/** The block at a height over the foot, the top one a little past its end; -1 for none. */
export function blockAt(blocks: Block[], height: number): number {
  const last = blocks.length - 1
  if (last < 0 || height > blocks[last].to + 6) return -1
  const found = blocks.findIndex((block) => height < block.to)
  return found < 0 ? last : found
}

/** A stretch of a bar on whole pixels, `share` of the way up from the foot. */
export function blockPath(
  { from, to, gap }: Pick<Block, "from" | "to" | "gap">,
  x: number,
  width: number,
  foot: number,
  share: number,
): string {
  const low = Math.round(from * share)
  const high = Math.round(to * share) - gap
  if (high <= low) return ""
  return `M${x} ${Math.round(foot) - high}h${width}v${high - low}h-${width}z`
}
