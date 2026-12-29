import { describe, expect, it } from "vitest"
import { HOUR, MINUTE, SECOND } from "./time"
import { clocked, clockedParts, clockedRound } from "./words"

describe("clocked", () => {
  it.each([
    [42 * SECOND, "42s"],
    [MINUTE - 1, "1m"],
    [5 * MINUTE, "5m"],
    [2 * HOUR - 20 * SECOND, "2h 0m"],
    [HOUR + 42 * MINUTE, "1h 42m"],
    [1200 * HOUR + 30 * MINUTE, "1,200h"],
  ])("says %i ms as %s", (ms, said) => {
    expect(clocked(ms)).toBe(said)
  })
})

describe("clockedRound", () => {
  it.each([
    [HOUR, "1h"],
    [30 * MINUTE, "30m"],
    [HOUR + 10 * MINUTE, "1h 10m"],
    [24 * HOUR, "24h"],
  ])("says %i ms as %s", (ms, said) => {
    expect(clockedRound(ms)).toBe(said)
  })
})

describe("clockedParts", () => {
  it.each([
    [
      7 * HOUR + 39.6 * MINUTE,
      2 * HOUR + 7.4 * MINUTE,
      "7h 40m",
      "2h 7m",
      "5h 33m",
    ],
    [658.9 * HOUR, 513.95 * HOUR, "658h", "514h", "144h"],
    [150 * HOUR, 1.5 * HOUR, "150h", "2h", "148h"],
    [90 * SECOND, 35 * SECOND, "2m", "1m", "1m"],
    [42 * SECOND, 12.4 * SECOND, "42s", "12s", "30s"],
    [5 * MINUTE, 20 * SECOND, "5m", "<1m", "5m"],
    [5 * MINUTE, 5 * MINUTE - SECOND, "5m", "5m", "<1m"],
  ])(
    "cuts %d ms at %d into two that add up",
    (whole, cut, said, part, rest) => {
      expect(clocked(whole)).toBe(said)
      expect(clockedParts(whole, cut)).toEqual({ part, rest })
    },
  )
})
