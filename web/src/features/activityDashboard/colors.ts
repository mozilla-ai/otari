import { REST } from "./lanes"
import type { Ledger } from "./ledger"
import { daysHeld, type PeriodId, periodOf, periodsOf } from "./period"

/**
 * The lane that has each color. The dearest models of all that is held have
 * them, and in every stretch each has its own or is gray. A shorter stretch
 * lends the colors of those not among its dearest to those that are, and where
 * it can a model is lent the same one again.
 */
export function colorsOf(costs: Map<number, number>[], models: number) {
  const base = Array.from({ length: Math.min(REST, models) }, (_, i) => i)
  return costs.reduce((before, cost) => {
    const of = (lane: number) => cost.get(lane) ?? 0
    const dearest = [...cost.keys()]
      .filter((lane) => of(lane) > 0)
      .sort((a, b) => of(b) - of(a) || a - b)
      .slice(0, REST)
    const colors = base.slice()
    const free = base.filter((lane) => !dearest.includes(lane))
    const lent = dearest
      .filter((lane) => !base.includes(lane))
      .sort((a, b) => before.indexOf(b) - before.indexOf(a))
    for (const lane of lent) {
      const again = free.indexOf(before.indexOf(lane))
      const [color] = free.splice(again < 0 ? free.length - 1 : again, 1)
      colors[color] = lane
    }
    return colors
  }, base)
}

/** The ledger with its first lanes given to the models that have a color in the period. */
export function colored(ledger: Ledger, id: PeriodId, now: number): Ledger {
  const { models, modelOf } = ledger
  const { start: since, work } = ledger.activity
  // Only what the stretch still reaches is counted, each inside the one before it.
  const starts = periodsOf(daysHeld(since, now))
    .map(({ value }) => ({ value, at: periodOf(value, now, since).edges[0] }))
    .sort((a, b) => a.at - b.at)
  const upTo = starts.slice(0, starts.findIndex((one) => one.value === id) + 1)
  const costs = upTo.map(() => new Map<number, number>())
  modelOf.forEach((lane, row) => {
    for (const [i, { at }] of upTo.entries()) {
      if (work.at[row] < at) break
      costs[i].set(lane, (costs[i].get(lane) ?? 0) + work.cost[row])
    }
  })
  const colors = colorsOf(costs, models.length)
  const order = [
    ...colors,
    ...models.map((_, lane) => lane).filter((lane) => !colors.includes(lane)),
  ]
  const place = models.map((_, lane) => order.indexOf(lane))
  return {
    ...ledger,
    models: order.map((lane) => models[lane]),
    modelOf: modelOf.map((lane) => place[lane] ?? -1),
  }
}
