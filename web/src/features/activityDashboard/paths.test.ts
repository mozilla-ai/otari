import { describe, expect, it } from "vitest"
import { clockUnder, roundOver } from "./paths"
import { HOUR, MINUTE, SECOND } from "./time"

describe("the line over the bars", () => {
  it("is the next round number, or the value where that is round", () => {
    expect([4, 7, 9, 95, 101, 274, 1_340_000_000].map(roundOver)).toEqual([
      4, 8, 10, 100, 150, 300, 1_500_000_000,
    ])
  })
})

describe("the line behind a stretch of time", () => {
  it("is the longest round time under the top", () => {
    const tops = [1120, 45 * SECOND, 67 * MINUTE, 30 * HOUR, 9000 * HOUR]
    expect(tops.map(clockUnder)).toEqual([
      SECOND,
      30 * SECOND,
      HOUR,
      24 * HOUR,
      500 * HOUR,
    ])
  })
})
