import { describe, expect, it } from "vitest"
import { HOUR, MINUTE, SECOND } from "./time"
import { clocked, lasted } from "./words"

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

describe("lasted", () => {
  it.each([
    [20, "0.1s"],
    [480, "0.5s"],
    [9_900, "9.9s"],
    [12_400, "12s"],
    [3 * MINUTE, "3m"],
  ])("says %i ms as %s", (ms, said) => {
    expect(lasted(ms)).toBe(said)
  })
})
