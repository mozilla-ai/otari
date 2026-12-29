import { describe, expect, it } from "vitest"
import { HOUR, MINUTE, SECOND } from "./time"
import { clocked, clockedRest, clockedRound } from "./words"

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

describe("clockedRest", () => {
  it.each([
    [7 * HOUR + 39.6 * MINUTE, 2 * HOUR + 7.4 * MINUTE, "5h 33m"],
    [658.9 * HOUR, 513.95 * HOUR, "145h"],
    [42 * SECOND, 0, "42s"],
  ])("leaves of %d ms beside %d what adds up", (whole, part, said) => {
    expect(clockedRest(whole, part)).toBe(said)
  })
})
