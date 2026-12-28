/** The place a name holds in every list and drawing: 0 is what cost most over all that is held. */
export interface Lane {
  name: string
  /** As its maker names it, for its mark. */
  id: string
}

/** What the page's address calls a lane. A model's name can get longer as more is read. */
export const keyOf = ({ id, name }: Lane) => id || name

const FILLS = ["bg-model-1", "bg-model-2", "bg-model-3", "bg-model-4"]
const INKS = ["fill-model-1", "fill-model-2", "fill-model-3", "fill-model-4"]

/** The first lane without a color of its own. Those from here on share one. */
export const REST = FILLS.length

export const fillOf = (lane: number) => FILLS[lane] ?? "bg-chart-cat-other"
export const inkOf = (lane: number) => INKS[lane] ?? "fill-chart-cat-other"

const AGENTS: Record<string, string> = {
  "claude-code": "Claude Code",
  codex: "Codex",
  cursor: "Cursor",
  opencode: "OpenCode",
}
export const agentName = (harness: string) =>
  Object.hasOwn(AGENTS, harness) ? AGENTS[harness] : harness || "Other clients"

const lastPart = (id: string) => id.split("/").at(-1) || id

/** Models without the path in front of them, except where two would then read the same. */
export function shortNames(ids: string[]): Map<string, string> {
  const count = new Map<string, number>()
  for (const id of new Set(ids)) {
    count.set(lastPart(id), (count.get(lastPart(id)) ?? 0) + 1)
  }
  return new Map(
    ids.map((id) => [id, count.get(lastPart(id)) === 1 ? lastPart(id) : id]),
  )
}

/** Lanes by what each name cost, and the lane of every row. `own` says which name a row has. */
export function lanesOf(
  names: Lane[],
  own: number[],
  cost: number[],
): { lanes: Lane[]; laneOf: Int16Array } {
  const nameOf = (row: number) => names[own[row]]?.name ?? "Unnamed"
  const weight = new Map<string, number>()
  own.forEach((_, row) => {
    weight.set(nameOf(row), (weight.get(nameOf(row)) ?? 0) + cost[row])
  })
  const order = [...weight].sort((a, b) => b[1] - a[1]).map(([name]) => name)
  const place = new Map(order.map((name, i) => [name, i]))
  return {
    lanes: order.map((name) => ({
      name,
      id: names.find((one) => one.name === name)?.id ?? "",
    })),
    laneOf: Int16Array.from(own, (_, row) => place.get(nameOf(row)) ?? -1),
  }
}
