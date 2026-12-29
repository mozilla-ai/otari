import { describe, expect, it } from "vitest"
import { litOf, SQUARES, squaresOf, tokensOf } from "./tokenSize"

describe("how big a session was", () => {
  it("lights a square more for about three times the tokens", () => {
    expect(
      [0, 1, 49_999, 50_000, 838_000, 3_200_000, 24_000_000, 175_000_000].map(
        litOf,
      ),
    ).toEqual([0, 1, 1, 2, 4, 5, 7, 9])
    expect(litOf(1e12)).toBe(SQUARES.length)
  })

  it("lights whole blocks at one, four and nine", () => {
    const widest = (count: number) =>
      Math.max(...SQUARES.slice(0, count).flat())
    expect([1, 4, 9].map(widest)).toEqual([0, 1, 2])
  })

  it("says the count to two figures", () => {
    const said = [
      0, 512, 28_300, 838_400, 999_900, 2_040_000, 3_214_000, 24_400_000,
      1.24e9,
    ]
    expect(said.map((one) => tokensOf(one).join(""))).toEqual([
      "0",
      "512",
      "28K",
      "838K",
      "1M",
      "2.0M",
      "3.2M",
      "24M",
      "1.2B",
    ])
  })
})

describe("whose each square is", () => {
  const shared = (...tokens: number[]) =>
    squaresOf(
      tokens.map((_, lane) => lane),
      new Map(tokens.entries()),
    ).join("")

  it("shares the lit squares out by tokens", () => {
    expect(shared(8_000_000)).toBe("000000")
    expect(shared(4_000_000, 4_000_000)).toBe("000111")
    expect(shared(1_000_000, 7_000_000)).toBe("011111")
  })

  it("gives a small model a square while there are enough", () => {
    expect(shared(8_000_000, 100, 100)).toBe("000012")
    expect(shared(10, 40_000, 20_000)).toBe("12")
  })

  it("leaves out a model that took nothing", () => {
    expect(shared(0, 8_000_000)).toBe("111111")
    expect(shared(0, 0)).toBe("")
  })
})
