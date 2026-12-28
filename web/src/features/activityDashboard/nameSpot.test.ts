import { describe, expect, it } from "vitest"
import { nameSpot } from "./nameSpot"

const bar = { left: 200, width: 20, top: 100 }
const bounds = { from: 0, to: 600, now: 500 }

describe("where the name of the tallest bar goes", () => {
  it("is over it", () => {
    expect(nameSpot("Sat 19", bar, [], bounds)?.foot).toBe(93)
  })

  it("is beside it where a line goes through, however steep", () => {
    const steep = [
      [0, 300],
      [209, 300],
      [210, 0],
      [600, 0],
    ] as const
    expect(nameSpot("Sat 19", bar, [steep], bounds)?.foot).toBe(109)
  })

  it("is nowhere where the bars beside it are as tall", () => {
    const flat = [
      [0, 90],
      [600, 90],
    ] as const
    const others = [170, 230].map((left) => ({ left, width: 20, top: 102 }))
    expect(nameSpot("Sat 19", bar, [flat], bounds)).toBeDefined()
    expect(nameSpot("Sat 19", bar, [flat], bounds, others)).toBeUndefined()
  })
})
