import { afterAll, beforeAll, describe, expect, it } from "vitest"
import { periodOf, placeOf, timeAt } from "./period"
import { HOUR, MINUTE } from "./time"

const zone = process.env.TZ
beforeAll(() => {
  process.env.TZ = "America/New_York"
})
afterAll(() => {
  if (zone === undefined) delete process.env.TZ
  else process.env.TZ = zone
})

const on = (month: number, day: number, hour: number, minute = 0) =>
  new Date(2026, month - 1, day, hour, minute).getTime()

const today = (now: number) => {
  const { edges, previous } = periodOf("today", now, 0)
  if (!previous) throw new Error("yesterday is held")
  return { edges, previous, held: timeAt(previous, placeOf(edges, now)) }
}

describe("today, where the clocks change", () => {
  it.each([
    ["forward", 3, 8, 23],
    ["back", 11, 1, 25],
    ["the day after they went forward", 3, 9, 24],
    ["the day after they went back", 11, 2, 24],
  ])("has each of its hours once: %s", (_, month, day, hours) => {
    const { edges } = today(on(month, day, 12))
    expect(edges).toHaveLength(hours + 1)
    expect(new Set(edges.map((edge, i) => edges[i + 1] - edge)).size).toBe(2)
    expect(edges[1] - edges[0]).toBe(HOUR)
    expect(edges.at(-1)).toBe(new Date(2026, month - 1, day + 1).getTime())
  })

  it.each([
    [3, 8],
    [3, 9],
    [11, 1],
    [11, 2],
  ])("is held against the same time the day before: %i/%i", (month, day) => {
    const { previous, held } = today(on(month, day, 15, 30))
    expect(held).toBe(on(month, day - 1, 15, 30))
    expect(previous[0]).toBe(on(month, day - 1, 0))
    expect(previous.at(-1)).toBe(on(month, day, 0))
    expect(
      previous.every((edge, i) => i === 0 || edge >= previous[i - 1]),
    ).toBe(true)
  })

  it("has a place for every quarter of an hour", () => {
    const { edges } = today(on(3, 8, 12))
    for (let at = edges[0]; at < edges[23]; at += 15 * MINUTE) {
      expect(timeAt(edges, placeOf(edges, at))).toBeCloseTo(at, -1)
    }
  })
})
