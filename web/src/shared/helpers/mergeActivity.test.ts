import { describe, expect, it } from "vitest"
import type { TraceActivity } from "@/client"
import { T0, testActivity } from "@/tests/traceActivity"
import { mergeActivity } from "./mergeActivity"

const MIN = 60_000

const read = ({ sessions, models, tasks, work }: TraceActivity) =>
  work.at.map((at, row) => ({
    at,
    session: `${sessions.workspace_id[work.session[row]]}/${sessions.id[work.session[row]]}`,
    model: models[work.model[row]].id,
    branch: tasks[work.task[row]]?.branch ?? null,
    cost: work.cost[row],
  }))

const held = testActivity({
  start: T0 - 60 * MIN,
  end: T0 + 5 * MIN,
  sessions: [
    { id: "shared", calls: [{ at: T0, cost: 1, task: "acme/web@one" }] },
    {
      id: "kept",
      harness: "codex",
      calls: [{ at: T0 + 3 * MIN, model: "gpt", cost: 2 }],
    },
  ],
})

const later = testActivity({
  start: T0 + 3 * MIN,
  end: T0 + 9 * MIN,
  sessions: [
    {
      id: "new",
      calls: [
        { at: T0 + 2 * MIN, model: "sonnet", cost: 4, task: "acme/web@two" },
      ],
    },
    {
      id: "shared",
      name: "Named since",
      calls: [
        { at: T0, cost: 1, task: "acme/web@one" },
        { at: T0 + 6 * MIN, model: "gpt", cost: 8 },
      ],
    },
  ],
})

describe("mergeActivity", () => {
  it("takes a session on both from the later one, and keeps the rest", () => {
    const merged = mergeActivity(held, later)
    expect(read(merged)).toEqual([
      { at: T0, session: "main/shared", model: "opus", branch: "one", cost: 1 },
      {
        at: T0 + 2 * MIN,
        session: "main/new",
        model: "sonnet",
        branch: "two",
        cost: 4,
      },
      {
        at: T0 + 3 * MIN,
        session: "main/kept",
        model: "gpt",
        branch: null,
        cost: 2,
      },
      {
        at: T0 + 6 * MIN,
        session: "main/shared",
        model: "gpt",
        branch: null,
        cost: 8,
      },
    ])
    expect(merged.sessions.name).toEqual([null, null, "Named since"])
    expect(merged.sessions.harness[0]).toBe("codex")
    expect([merged.start, merged.end]).toEqual([held.start, later.end])
  })

  it("joins nothing over a gap", () => {
    const start = held.end + 1
    const beyond = testActivity({
      start,
      end: start + MIN,
      sessions: [{ id: "new", calls: [{ at: start, cost: 1 }] }],
    })
    expect(mergeActivity(held, beyond)).toBe(beyond)
  })

  it("changes nothing where nothing was read since", () => {
    const merged = mergeActivity(
      held,
      testActivity({ start: held.end, end: T0 + 9 * MIN }),
    )
    expect(read(merged)).toEqual(read(held))
  })

  it("keeps two workspaces' sessions of one id apart", () => {
    const elsewhere = testActivity({
      sessions: [
        { id: "kept", workspace: "other", calls: [{ at: T0, cost: 16 }] },
      ],
    })
    const sessions = read(mergeActivity(held, elsewhere)).map(
      (one) => one.session,
    )
    expect(sessions).toEqual(["main/shared", "other/kept", "main/kept"])
  })
})
