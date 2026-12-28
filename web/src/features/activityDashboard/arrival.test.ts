import { describe, expect, it } from "vitest"
import { ARRIVAL, grown, newArrival, risen, STUB } from "./arrival"
import { heightAt, type Point } from "./paths"

const frames = (arrival: ReturnType<typeof newArrival>, count: number) => {
  let at = 0
  for (let i = 0; i <= count; i++) at = arrival.at(1000 + i * 16)
  return at
}

describe("the arrival", () => {
  it("starts with the first frame, whenever that comes", () => {
    expect(newArrival().at(5000)).toBe(0)
  })

  it("waits for a slow frame rather than skip what it would have shown", () => {
    const arrival = newArrival()
    arrival.at(0)
    expect(arrival.at(900)).toBeLessThan(50)
  })

  it("goes once for everything that asks within a frame", () => {
    const arrival = newArrival()
    arrival.at(0)
    expect(arrival.at(16)).toBe(arrival.at(16))
  })

  it("is over sooner once somebody uses the page, and at once when told", () => {
    const hurried = newArrival()
    hurried.hurry()
    expect(frames(hurried, 14)).toBe(ARRIVAL)
    const finished = newArrival()
    finished.finish()
    expect(finished.at(0)).toBe(ARRIVAL)
  })
})

describe("a bar", () => {
  it("rises from the mark it had, the last one as the line lands", () => {
    const at = (front: number) => ({ isWhole: false, front, ahead: 0 })
    expect(risen(at(0.5), 0, 10)).toBe(1)
    expect(risen(at(0.5), 9, 10)).toBe(0)
    expect(risen(at(1), 9, 10)).toBeCloseTo(1)
    expect(grown(40, 0.001)).toBeCloseTo(STUB, 1)
  })

  it("never shows anything for a day of nothing", () => {
    expect(grown(0, 0.4)).toBe(0)
  })
})

it("reads the curve's own height, and the points' at the points", () => {
  const points: Point[] = [
    [0, 90],
    [10, 40],
    [20, 40],
    [30, 5],
  ]
  for (const [x, y] of points) expect(heightAt(points, x)).toBeCloseTo(y)
  expect(heightAt(points, 15)).toBeCloseTo(40)
  expect(heightAt(points, 99)).toBe(5)
})
