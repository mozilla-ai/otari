import type { SessionRow } from "./sessions"

/** Under this a block could be neither seen nor pressed. One pixel of it is the gap over it. */
const LEAST = 4

/** One session in a bar, or all those too small for a block of their own. */
export interface Block {
  rows: SessionRow[]
  cost: number
  /** Pixels over the foot. */
  from: number
  to: number
}

/** A bar cut into its sessions, dearest at the foot. */
export function pileOf(sessions: SessionRow[], height: number): Block[] {
  const rows = [...sessions].sort((a, b) => b.cost - a.cost)
  const total = rows.reduce((sum, row) => sum + row.cost, 0)
  if (total <= 0) return []
  const tall = Math.max(1, Math.round(height))
  const blocks: Block[] = []
  let sum = 0
  let from = 0
  for (const [i, row] of rows.entries()) {
    const to = Math.round(((sum + row.cost) / total) * tall)
    const isLast = i === rows.length - 1
    if (to - from < LEAST && !isLast) {
      blocks.push({ rows: rows.slice(i), cost: total - sum, from, to: tall })
      break
    }
    blocks.push({ rows: [row], cost: row.cost, from, to })
    sum += row.cost
    from = to
  }
  return blocks.filter((block) => block.to > block.from)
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
  { from, to }: Pick<Block, "from" | "to">,
  isTop: boolean,
  x: number,
  width: number,
  foot: number,
  share: number,
): string {
  const low = Math.round(from * share)
  const high = Math.round(to * share) - (isTop ? 0 : 1)
  if (high <= low) return ""
  return `M${x} ${Math.round(foot) - high}h${width}v${high - low}h-${width}z`
}
