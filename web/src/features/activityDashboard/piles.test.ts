import { describe, expect, it } from "vitest"
import { T0, testActivity } from "@/tests/traceActivity"
import { REST } from "./lanes"
import { ledgerOf, picked } from "./ledger"
import { periodOf } from "./period"
import { blockAt, blockPath, costOfLane, pileOf } from "./piles"
import { type SessionRow, sessionBins } from "./sessions"
import { DAY, HOUR } from "./time"

const costing = (...costs: number[]) =>
  costs.map(
    (cost, i) =>
      ({
        key: `${i}`,
        session: i,
        cost,
        byModel: new Map([[0, cost]]),
      }) as unknown as SessionRow,
  )

const one = (costs: number[], height: number, isCut = true) =>
  pileOf(costing(...costs), height, isCut)

describe("a bar cut into its sessions", () => {
  it("puts the dearest at the foot and the small ones together on top", () => {
    const pile = one([1, 60, 2, 37], 100)
    expect(pile.map((block) => block.rows.map((row) => row.session))).toEqual([
      [1],
      [3],
      [2, 0],
    ])
    expect(pile.map(({ from, to }) => [from, to])).toEqual([
      [0, 60],
      [60, 97],
      [97, 100],
    ])
  })

  it("keeps the whole height, whatever is in it", () => {
    for (const costs of [[1], [5, 1, 1, 1], Array(60).fill(1)]) {
      const pile = one(costs, 90)
      expect(pile[0].from).toBe(0)
      expect(pile[pile.length - 1].to).toBe(90)
      pile.slice(1).forEach((block, i) => {
        expect(block.from).toBe(pile[i].to)
      })
    }
    expect(one([0, 0], 90)).toEqual([])
  })

  it("finds the block at a height, and none well over the bar", () => {
    const pile = one([60, 40], 100)
    expect([0, 59, 60, 104, 107].map((at) => blockAt(pile, at))).toEqual([
      0, 0, 1, 1, -1,
    ])
    expect(blockAt([], 0)).toBe(-1)
  })

  it("sets big sessions apart and leaves small ones in one piece", () => {
    expect(one([50, 30, 4, 4, 1, 1], 90).map(({ gap }) => gap)).toEqual([
      1, 1, 0, 0, 0,
    ])
    expect(one([88, 1, 1], 90).map(({ gap }) => gap)).toEqual([0, 0])
    expect(one([50, 40], 90, false).map(({ gap }) => gap)).toEqual([0, 0])
  })

  it("leaves the gap out of what is drawn", () => {
    const at = { from: 0, to: 10 }
    expect(blockPath({ ...at, gap: 2 }, 0, 5, 50, 1)).toContain("v8")
    expect(blockPath({ ...at, gap: 0 }, 0, 5, 50, 1)).toContain("v10")
  })
})

describe("a bar by model", () => {
  const row = (session: number, ...byModel: [number, number][]) =>
    ({
      session,
      cost: byModel.reduce((sum, [, cost]) => sum + cost, 0),
      byModel: new Map(byModel),
    }) as SessionRow

  it("stacks the models in order, each session where its money went", () => {
    const rows = [row(0, [1, 20], [0, 30]), row(1, [0, 40]), row(2, [6, 10])]
    const pile = pileOf(rows, 100, true)
    expect(
      pile.map(({ lane, rows, from, to }) => [lane, rows[0].session, from, to]),
    ).toEqual([
      [0, 1, 0, 40],
      [0, 0, 40, 70],
      [1, 0, 70, 90],
      [REST, 2, 90, 100],
    ])
    expect(costOfLane(pile[2], 1)).toBe(20)
    expect(costOfLane(pile[2], 0)).toBe(0)
  })

  it("puts a model too thin for a band with the others", () => {
    const pile = pileOf([row(0, [0, 90], [1, 3], [7, 7])], 100, true)
    expect(pile.map(({ lane, cost }) => [lane, cost])).toEqual([
      [0, 90],
      [REST, 10],
    ])
    expect(pile[1].to).toBe(100)
  })
})

it("gives each bin the sessions that ran in it, one over midnight in both", () => {
  const activity = testActivity({
    sessions: [
      {
        id: "over midnight",
        calls: [
          { at: T0 - DAY, cost: 2, model: "a" },
          { at: T0 - HOUR, cost: 3, model: "b" },
        ],
      },
      { id: "one", calls: [{ at: T0 - HOUR, cost: 5, model: "a" }] },
    ],
  })
  const ledger = ledgerOf(activity)
  const rows = picked(ledger, { model: -1, agent: -1 })
  const { edges } = periodOf("7d", T0, activity.start)
  const bins = sessionBins(ledger, rows, edges, T0)
  expect(bins.map((bin) => bin.map((row) => row.cost))).toEqual([
    [],
    [],
    [],
    [],
    [],
    [2],
    [3, 5],
  ])
})
