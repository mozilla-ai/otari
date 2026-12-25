import { describe, expect, it } from "vitest"
import { blockAt, blockPath, pileOf } from "./piles"
import type { SessionRow } from "./sessions"

const session = (cost: number, i = 0): SessionRow => ({
  key: `${i}`,
  session: i,
  start: 0,
  end: 0,
  repo: "",
  branch: "",
  name: "",
  agent: 0,
  models: [0],
  tokens: 0,
  failed: 0,
  cost,
  byModel: new Map([[0, cost]]),
})
const pile = (costs: number[], height: number) =>
  pileOf(costs.map(session), height)

describe("a bar of sessions", () => {
  it("stands the dearest at the foot, each as tall as its share", () => {
    const blocks = pile([10, 60, 30], 100)
    expect(blocks.map(({ from, to, cost }) => [from, to, cost])).toEqual([
      [0, 60, 60],
      [60, 90, 30],
      [90, 100, 10],
    ])
  })

  it("puts those too small to press in one block that keeps their cost", () => {
    const blocks = pile([90, 1, 2, 3, 4], 100)
    expect(blocks.map((block) => block.rows.length)).toEqual([1, 1, 3])
    expect(blocks.at(-1)).toMatchObject({ cost: 6, from: 94, to: 100 })
  })

  it("is one block where the whole bar is too short to be cut", () => {
    expect(pile([1, 1, 1], 3).map((block) => block.rows.length)).toEqual([3])
    expect(pile([0.01], 0.2)).toMatchObject([{ from: 0, to: 1 }])
  })

  it("is nothing where nothing was spent", () => {
    expect(pile([], 0)).toEqual([])
    expect(pile([0, 0], 0)).toEqual([])
  })
})

describe("the block at a height", () => {
  const blocks = pile([60, 40], 100)
  it("is found from the foot up, and a little over the top", () => {
    expect([0, 59, 60, 100, 106].map((at) => blockAt(blocks, at))).toEqual([
      0, 0, 1, 1, 1,
    ])
    expect(blockAt(blocks, 107)).toBe(-1)
    expect(blockAt([], 0)).toBe(-1)
  })
})

describe("a block's drawing", () => {
  it("leaves a pixel over itself, except at the top of its bar", () => {
    const [low, high] = pile([60, 40], 100)
    expect(blockPath(low, false, 5, 10, 200, 1)).toBe("M5 141h10v59h-10z")
    expect(blockPath(high, true, 5, 10, 200, 1)).toBe("M5 100h10v40h-10z")
    expect(blockPath(low, false, 5, 10, 200, 0)).toBe("")
  })
})
