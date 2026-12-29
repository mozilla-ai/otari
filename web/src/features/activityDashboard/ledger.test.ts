import { describe, expect, it } from "vitest"
import { T0, testActivity } from "@/tests/traceActivity"
import { agentName, shortNames } from "./lanes"
import {
  aheadOf,
  binOf,
  binsOf,
  ledgerOf,
  picked,
  runningOf,
  sharesOf,
  slowestOf,
  spentIn,
  whenSpent,
} from "./ledger"
import { daysHeld, periodOf, periodsOf, placeOf, timeAt } from "./period"
import { sessionBins, sessionDays } from "./sessions"
import { DAY, HOUR, MINUTE } from "./time"

const NOBODY = { model: -1, agent: -1 }

/** One call a day at the same hour, a dollar each, for five weeks up to T0. */
const daily = () =>
  testActivity({
    sessions: Array.from({ length: 35 }, (_, i) => ({
      id: `s${i}`,
      calls: [{ at: T0 - (35 - i) * DAY + HOUR, cost: 1, model: "a", in: 10 }],
    })),
  })

describe("the ledger", () => {
  it("adds up what was spent between two instants", () => {
    const ledger = ledgerOf(daily())
    const run = runningOf(ledger, picked(ledger, NOBODY))
    expect(spentIn(run, T0 - 7 * DAY, T0)).toBe(7)
    expect(spentIn(run, T0, T0 + DAY)).toBe(0)
  })

  it("spends a quarter of an hour evenly, whenever in it the row began", () => {
    const at = T0 + 7 * MINUTE
    const ledger = ledgerOf(
      testActivity({ sessions: [{ id: "a", calls: [{ at, cost: 3 }] }] }),
    )
    const run = runningOf(ledger, picked(ledger, NOBODY))
    const spentBy = (minutes: number) =>
      spentIn(run, T0 - DAY, T0 + minutes * MINUTE)
    expect([0, 5, 10, 15, 60].map(spentBy)).toEqual([0, 1, 2, 3, 3])
  })

  it("follows the usual pace ahead, and says when an amount is spent", () => {
    const ledger = ledgerOf(daily())
    const run = runningOf(ledger, picked(ledger, NOBODY))
    const points = aheadOf(run, T0, T0 + 10 * DAY, DAY)
    expect(points[points.length - 1].more).toBeCloseTo(10)
    expect(whenSpent(points, 4)).toBeCloseTo(T0 + 4 * DAY, -3)
    expect(whenSpent(points, 400)).toBeUndefined()
  })

  it("reads the usual pace from when every call is known", () => {
    // The call a week ago is of a session still open when the window began.
    const calls = [T0 - 8 * DAY, T0 - 2 * DAY, T0 - DAY]
    const ledger = ledgerOf(
      testActivity({
        start: T0 - 2 * DAY,
        sessions: [{ id: "a", calls: calls.map((at) => ({ at, cost: 1 })) }],
      }),
    )
    const run = runningOf(ledger, picked(ledger, NOBODY))
    const points = aheadOf(run, T0, T0 + 4 * DAY, DAY)
    expect(points[points.length - 1].more).toBeCloseTo(4)
  })

  it.each([0, 14])(
    "follows all of what a first call cost, %i minutes into its quarter",
    (minutes) => {
      const at = T0 + minutes * MINUTE
      const ledger = ledgerOf(
        testActivity({ sessions: [{ id: "a", calls: [{ at, cost: 90 }] }] }),
      )
      const run = runningOf(ledger, picked(ledger, NOBODY))
      const now = T0 + DAY
      expect(aheadOf(run, now, now + DAY, DAY).at(-1)?.more).toBeCloseTo(90)
    },
  )

  it("ends the bin that is under way now", () => {
    const calls = [T0 - 1, T0 + MINUTE].map((at) => ({ at, cost: 1 }))
    const ledger = ledgerOf(testActivity({ sessions: [{ id: "a", calls }] }))
    const rows = picked(ledger, NOBODY)
    const period = periodOf("7d", T0, T0 - DAY)
    const bins = binsOf(ledger, rows, runningOf(ledger, rows), period, T0)
    expect(bins.at(-1)?.cost).toBe(1)
  })

  it("gives the bins, the shares and the days the same total", () => {
    const activity = testActivity({
      sessions: [
        {
          id: "over midnight",
          calls: [
            { at: T0 - DAY, cost: 2, model: "a" },
            { at: T0 - HOUR, cost: 3, model: "b", failed: true },
          ],
        },
        { id: "one", calls: [{ at: T0 - HOUR, cost: 5, model: "a" }] },
      ],
    })
    const ledger = ledgerOf(activity)
    const rows = picked(ledger, NOBODY)
    const run = runningOf(ledger, rows)
    const period = periodOf("7d", T0, activity.start)
    const bins = binsOf(ledger, rows, run, period, T0)
    const shares = sharesOf(ledger, ledger.modelOf, rows, 0, T0)
    const days = sessionDays(ledger, rows, 0, T0)
    const pieces = sessionBins(ledger, rows, period.edges, T0)
    const sum = (all: { cost: number }[]) =>
      all.reduce((total, one) => total + one.cost, 0)
    expect([sum(bins), sum(shares), sum(days)]).toEqual([10, 10, 10])
    expect(pieces.map(sum)).toEqual(bins.map((bin) => bin.cost))
    expect(pieces.at(-1)?.map((one) => [...one.byModel.values()])).toEqual([
      [3],
      [5],
    ])
    expect(days.map((day) => day.rows.length)).toEqual([2, 1])
    expect(shares.map((one) => ledger.models[one.lane].name)).toEqual([
      "a",
      "b",
    ])
    expect(bins.at(-1)?.failed).toBe(1)
  })
})

describe("a bin", () => {
  it("counts the calls of every row, and how long each one took", () => {
    const activity = testActivity({
      sessions: [
        {
          id: "a",
          calls: [2000, 9000, 10_000, 4000].map((ms, i) => ({
            at: T0 + i,
            ms,
            failed: i === 3,
          })),
        },
      ],
    })
    // As the server answers: one row for the quarter of an hour.
    activity.work.took[0] = [90, 100, 20]
    activity.work.took[1] = []
    activity.work.took[2] = []
    const ledger = ledgerOf(activity)
    const rows = picked(ledger, NOBODY)
    const { at } = runningOf(ledger, rows)
    const bin = binOf(ledger, rows, at, T0, T0 + HOUR)
    expect([bin.calls, bin.failed]).toEqual([4, 1])
    expect([...bin.took]).toEqual([20, 90, 100])
  })

  /** What the slowest tenth took, with these calls on each of the last days. */
  const slowest = (days: number[][], failed: number[] = []) => {
    const from = T0 - days.length * DAY
    const ledger = ledgerOf(
      testActivity({
        start: from,
        sessions: days.map((calls, day) => ({
          id: `s${day}`,
          calls: [
            ...calls.map((ms) => ({ at: from + day * DAY, ms })),
            ...failed.map((ms) => ({
              at: from + day * DAY,
              ms,
              failed: true,
            })),
          ],
        })),
      }),
    )
    const rows = picked(ledger, NOBODY)
    const { at } = runningOf(ledger, rows)
    const bins = days.map((_, day) =>
      binOf(ledger, rows, at, from + day * DAY, from + (day + 1) * DAY),
    )
    return slowestOf(binOf(ledger, rows, at, from, T0), bins)
  }
  const quick = (count: number) => Array.from({ length: count }, () => 1000)

  it("takes the slowest tenth of the whole stretch, wherever its days have it", () => {
    expect(slowest([quick(10), [...quick(8), 60_000, 30_000]])).toEqual({
      whole: 90_000,
      bins: [0, 90_000],
    })
  })

  it("shares the tenth out among calls that took the same", () => {
    expect(slowest([quick(10), quick(30)])).toEqual({
      whole: 4000,
      bins: [1000, 3000],
    })
  })

  it("has none in fewer than ten calls, or in those that failed", () => {
    expect(slowest([quick(9), []])).toEqual({ whole: 0, bins: [0, 0] })
    expect(
      slowest([quick(5)], [90_000, 90_000, 90_000, 90_000, 90_000]),
    ).toEqual({ whole: 0, bins: [0] })
  })
})

describe("the names", () => {
  it("leave out a model's path, except where two would read the same", () => {
    const names = shortNames(["lab/big", "lab/small", "other/small"])
    expect([...names.values()]).toEqual(["big", "lab/small", "other/small"])
  })

  it("leave an agent nobody has heard of as it calls itself", () => {
    expect(
      ["codex", "", "my-agent", "__proto__", "constructor"].map(agentName),
    ).toEqual([
      "Codex",
      "Other clients",
      "my-agent",
      "__proto__",
      "constructor",
    ])
  })
})

describe("a session's row", () => {
  it("is named by what it cost most on, and by its own name off a branch", () => {
    const activity = testActivity({
      sessions: [
        {
          id: "a",
          name: "Tidy the docs",
          calls: [
            { at: T0, cost: 1, task: "acme/web@main" },
            { at: T0 + 1, cost: 3, task: "acme/api@fix-login" },
          ],
        },
        {
          id: "b",
          name: "Ship it",
          calls: [{ at: T0 + 2, cost: 1, task: "acme/web@main" }],
        },
      ],
    })
    const ledger = ledgerOf(activity)
    const [day] = sessionDays(ledger, picked(ledger, NOBODY), T0, T0 + HOUR)
    expect(
      day.rows.map(({ repo, branch, name }) => [repo, branch, name]),
    ).toEqual([
      ["web", "", "Ship it"],
      ["api", "fix-login", "Tidy the docs"],
    ])
  })

  it("counts its calls, and the tokens of each model", () => {
    const at = T0
    const calls = [
      { at, model: "big", cost: 5, in: 200, out: 20 },
      { at, model: "small", cost: 1, in: 900, out: 90 },
      { at: at + MINUTE, model: "small", in: 0, out: 0, failed: true },
    ]
    const ledger = ledgerOf(testActivity({ sessions: [{ id: "a", calls }] }))
    const [day] = sessionDays(ledger, picked(ledger, NOBODY), T0, T0 + HOUR)
    const [row] = day.rows
    expect([row.calls, row.failed, row.tokens]).toEqual([3, 1, 1210])
    expect(
      [...row.tokensByModel].map(([lane, tokens]) => [
        ledger.models[lane].name,
        tokens,
      ]),
    ).toEqual([
      ["big", 220],
      ["small", 990],
    ])
  })
})

describe("a period", () => {
  it("offers all there is under the days it is, and not twice where that is a week", () => {
    const labels = (days: number) =>
      periodsOf(daysHeld(T0 - days * DAY, T0)).map((one) => one.label)
    expect(labels(30).at(-1)).toBe("30 days")
    expect(labels(400).at(-1)).toBe("90 days")
    expect(labels(5)).toEqual(["Today", "7 days", "This month"])
  })

  it("starts where the sessions kept do", () => {
    const since = T0 - 5 * DAY
    expect(periodOf("month", T0, since).from).toBe(since)
    expect(periodOf("all", T0, T0 - 30 * DAY).edges).toHaveLength(31)
  })

  it("compares a month with the one before it only where that is held", () => {
    expect(periodOf("month", T0, T0 - 90 * DAY).previous).toHaveLength(32)
    expect(periodOf("month", T0, T0 - 20 * DAY).previous).toBeNull()
  })

  it("finds an instant's place and the way back", () => {
    const { edges } = periodOf("month", T0, 0)
    expect(edges).toHaveLength(31)
    expect(timeAt(edges, placeOf(edges, T0))).toBeCloseTo(T0, -1)
    expect(placeOf(edges, edges[30] + DAY)).toBe(30)
  })
})
