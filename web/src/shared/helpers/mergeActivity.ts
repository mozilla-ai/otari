import type { TraceActivity } from "@/client"

type Work = TraceActivity["work"]

/** Two lists as one, and where each entry of the second went. */
function union<T>(
  held: readonly T[],
  later: readonly T[],
  keyOf: (one: T) => string,
) {
  const all = [...held]
  const at = new Map(held.map((one, index) => [keyOf(one), index]))
  const to = later.map((one) => {
    const key = keyOf(one)
    const known = at.get(key)
    if (known !== undefined) return known
    at.set(key, all.length)
    return all.push(one) - 1
  })
  return { all, to }
}

const moved = (places: readonly number[]) => (index: number) =>
  index < 0 ? index : places[index]

/**
 * What was read later laid over what was held. Both hold whole sessions, so one
 * that is on both is the later one's. Where the later one starts only after the
 * other's end, what ran between them is not known, so it is all there is.
 */
export function mergeActivity(
  held: TraceActivity,
  later: TraceActivity,
): TraceActivity {
  if (later.start > held.end) return later
  const models = union(held.models, later.models, ({ provider, id }) =>
    JSON.stringify([provider, id]),
  )
  const tasks = union(held.tasks, later.tasks, ({ repo, branch }) =>
    JSON.stringify([repo, branch]),
  )
  const keyOf = ({ sessions }: TraceActivity, row: number) =>
    `${sessions.workspace_id[row]}:${sessions.id[row]}`
  const replaced = new Set(later.sessions.id.map((_, row) => keyOf(later, row)))
  const kept = [...held.sessions.id.keys()].filter(
    (row) => !replaced.has(keyOf(held, row)),
  )
  const place = new Map(kept.map((row, index) => [row, index]))

  const sides: [Work, Work] = [
    {
      ...held.work,
      session: held.work.session.map((row) => place.get(row) ?? -1),
    },
    {
      ...later.work,
      session: later.work.session.map((row) => kept.length + row),
      model: later.work.model.map(moved(models.to)),
      task: later.work.task.map(moved(tasks.to)),
    },
  ]
  const rows = sides
    .flatMap((work) => work.at.map((at, row) => ({ work, at, row })))
    .filter(({ work, row }) => work.session[row] >= 0)
    .sort((a, b) => a.at - b.at)
  const columns = Object.keys(later.work) as (keyof Work)[]

  const both = <T>(of: (one: TraceActivity) => T[]): T[] => [
    ...kept.map((row) => of(held)[row]),
    ...of(later),
  ]
  return {
    organization_id: later.organization_id,
    start: Math.min(held.start, later.start),
    end: Math.max(held.end, later.end),
    models: models.all,
    tasks: tasks.all,
    sessions: {
      id: both((one) => one.sessions.id),
      workspace_id: both((one) => one.sessions.workspace_id),
      name: both((one) => one.sessions.name),
      harness: both((one) => one.sessions.harness),
    },
    work: Object.fromEntries(
      columns.map((name) => [
        name,
        rows.map(({ work, row }) => work[name][row]),
      ]),
    ) as Work,
  }
}
