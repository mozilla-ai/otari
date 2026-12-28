import { describe, expect, it } from "vitest"
import { T0, testActivity } from "@/tests/traceActivity"
import { colored, colorsOf } from "./colors"
import { ledgerOf, picked, sharesOf } from "./ledger"
import { DAY, HOUR } from "./time"

const costs = (of: Record<number, number>) =>
  new Map(Object.entries(of).map(([lane, cost]) => [Number(lane), cost]))
const all = costs({ 0: 90, 1: 80, 2: 70, 3: 60, 4: 50, 5: 40 })

describe("the models' colors", () => {
  it("go to the dearest, as many as there are", () => {
    expect(colorsOf([all], 6)).toEqual([0, 1, 2, 3])
    expect(colorsOf([costs({ 0: 1 })], 2)).toEqual([0, 1])
    expect(colorsOf([costs({})], 0)).toEqual([])
  })

  it("stay where they are when only the order changes", () => {
    const week = costs({ 3: 9, 2: 8, 1: 7, 0: 6, 5: 1 })
    expect(colorsOf([all, week], 6)).toEqual([0, 1, 2, 3])
  })

  it("lend one on only from a model out of the first four", () => {
    const week = costs({ 5: 9, 0: 8, 1: 7, 3: 6, 2: 1 })
    expect(colorsOf([all, week], 6)).toEqual([0, 1, 5, 3])
  })

  it("are the same again for a model that is lent one twice", () => {
    const month = costs({ 4: 9, 5: 8, 0: 7, 1: 6 })
    const lent = colorsOf([all, month], 6)
    expect([...lent].sort()).toEqual([0, 1, 4, 5])
    const week = costs({ 5: 9, 0: 8, 1: 7, [lent[2]]: 6 })
    expect(colorsOf([all, month, week], 6)[2]).toBe(lent[2])
  })

  it("never change for the dearest of all, whatever was lent meanwhile", () => {
    const month = costs({ 4: 9, 5: 8, 0: 7, 1: 6 })
    const week = costs({ 3: 9, 0: 8, 1: 7, 4: 6 })
    expect(colorsOf([all, month, week], 6)).toEqual([0, 1, 4, 3])
  })

  it("leave a color with its model when the stretch has fewer than four", () => {
    expect(colorsOf([all, costs({ 5: 1 })], 6)).toEqual([0, 1, 2, 5])
  })
})

describe("a ledger in the colors of a period", () => {
  const activity = testActivity({
    start: T0 - 30 * DAY,
    sessions: [
      ...["a", "b", "c", "d", "e"].map((model, i) => ({
        id: model,
        calls: [{ at: T0 - 20 * DAY, cost: 50 - i * 10, model }],
      })),
      { id: "today", calls: [{ at: T0 - HOUR, cost: 5, model: "e" }] },
    ],
  })
  const names = (id: "today" | "all") =>
    colored(ledgerOf(activity), id, T0).models.map(({ name }) => name)

  it("gives one to a model that is among the dearest only then", () => {
    expect(names("all")).toEqual(["a", "b", "c", "d", "e"])
    expect(names("today")).toEqual(["a", "b", "c", "e", "d"])
  })

  it("leaves every model with what it cost", () => {
    const ledger = colored(ledgerOf(activity), "today", T0)
    const rows = picked(ledger, { model: -1, agent: -1 })
    const shares = sharesOf(ledger, ledger.modelOf, rows, 0, T0)
    expect(
      Object.fromEntries(
        shares.map(({ lane, cost }) => [ledger.models[lane].name, cost]),
      ),
    ).toEqual({ a: 50, b: 40, c: 30, d: 20, e: 15 })
  })
})
