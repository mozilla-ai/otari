import { describe, expect, it } from "vitest"
import { roundOver } from "./paths"

describe("the line over the bars", () => {
  it("is the next round number, or the value where that is round", () => {
    expect([4, 7, 9, 95, 101, 274, 1_340_000_000].map(roundOver)).toEqual([
      4, 8, 10, 100, 150, 300, 1_500_000_000,
    ])
  })
})
