/** Tokens from which a session has one more square: about three times as many each. */
const STEPS = [1, 5e4, 1.5e5, 5e5, 1.5e6, 5e6, 1.5e7, 5e7, 1.5e8]

/** Out from the corner, column then row, so what is lit gets bigger and not only fuller. */
export const SQUARES = [
  [0, 0],
  [1, 0],
  [0, 1],
  [1, 1],
  [2, 0],
  [2, 1],
  [0, 2],
  [1, 2],
  [2, 2],
] as const

/** How many of the nine squares are lit. */
export const litOf = (tokens: number) =>
  STEPS.filter((step) => tokens >= step).length

/**
 * The model lane of each lit square: every model has one while there are enough,
 * and the rest go by the tokens each took. `lanes` come dearest first and keep that order.
 */
export function squaresOf(lanes: number[], tokens: Map<number, number>) {
  const of = (lane: number) => tokens.get(lane) ?? 0
  const used = lanes.filter((lane) => of(lane) > 0)
  const all = used.reduce((sum, lane) => sum + of(lane), 0)
  const lit = litOf(all)
  const held = new Map(
    [...used]
      .sort((a, b) => of(b) - of(a))
      .slice(0, lit)
      .map((lane) => [lane, 1]),
  )
  const missing = (lane: number) =>
    (of(lane) / all) * lit - (held.get(lane) ?? 0)
  for (let left = lit - held.size; left > 0; left--) {
    const next = [...held.keys()].reduce((a, b) =>
      missing(b) > missing(a) ? b : a,
    )
    held.set(next, (held.get(next) ?? 0) + 1)
  }
  return used.flatMap((lane) => Array<number>(held.get(lane) ?? 0).fill(lane))
}

const whole = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 0,
})
const toATenth = new Intl.NumberFormat("en-US", {
  notation: "compact",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
})

/** "3.2M" as its number and its unit, to two figures: the size is what is asked, not the count. */
export function tokensOf(tokens: number): [figure: string, unit: string] {
  const isShort =
    tokens >= 1e3 && toATenth.format(tokens).length === "3.2M".length
  const parts = (isShort ? toATenth : whole).formatToParts(tokens)
  const unit = parts.find(({ type }) => type === "compact")?.value ?? ""
  return [
    parts
      .filter(({ type }) => type !== "compact")
      .map(({ value }) => value)
      .join(""),
    unit,
  ]
}
