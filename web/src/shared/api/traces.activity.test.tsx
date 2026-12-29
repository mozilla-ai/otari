import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"
import type { TraceActivity } from "@/client"
import * as apiClient from "@/shared/api/client"
import { ORGANIZATION_CONTEXT } from "@/shared/api/queryKeys"
import { useTraceActivity, useTraceActivityTools } from "@/shared/api/traces"
import { organizationContext } from "@/tests/fixtures"
import { T0, testActivity, testTools } from "@/tests/traceActivity"

afterEach(() => {
  vi.restoreAllMocks()
})

const HERE = organizationContext()
const THERE = {
  ...HERE,
  organization: { ...HERE.organization, id: "org-there" },
}

/** What one session cost, on a branch, as an organization's own answer. */
const answer = (
  id: string,
  branch: string,
  organization = HERE.organization.id,
) =>
  testActivity({
    organization,
    start: T0,
    end: T0 + 1000,
    sessions: [
      { id, calls: [{ at: T0, cost: 1, task: `acme/web@${branch}` }] },
    ],
  })

/** The hook over these answers in turn, and a way to ask for the next one. */
function setUp(answers: TraceActivity[]) {
  return over(answers, () => useTraceActivity("me"))
}

function over<A, R extends { refetch: () => unknown }>(
  answers: A[],
  hook: () => R,
) {
  let now = HERE
  vi.spyOn(apiClient, "apiFetch").mockImplementation(((input: unknown) =>
    Promise.resolve(
      String(input) === "/organizations/me" ? now : answers.shift(),
    )) as typeof apiClient.apiFetch)
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  client.setQueryData(ORGANIZATION_CONTEXT, HERE)
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const { result } = renderHook(hook, { wrapper })
  return {
    client,
    result,
    moveTo: (next: typeof HERE) => {
      now = next
    },
    again: () => act(() => result.current.refetch()),
  }
}

it("takes a branch that was reported after the call", async () => {
  const { result, again } = setUp([
    answer("a", "main"),
    answer("a", "main"),
    answer("a", "fix-login"),
  ])
  await waitFor(() => expect(result.current.data?.tasks[0].branch).toBe("main"))
  await again()
  await again()
  await waitFor(() => {
    const { tasks, work } = result.current.data as TraceActivity
    expect(tasks[work.task[0]].branch).toBe("fix-login")
  })
})

it("keeps the sessions of an organization another tab moved to apart", async () => {
  const { client, result, moveTo, again } = setUp([
    answer("here", "main"),
    answer("there", "main", "org-there"),
    answer("there", "main", "org-there"),
  ])
  await waitFor(() =>
    expect(result.current.data?.sessions.id).toEqual(["here"]),
  )

  moveTo(THERE)
  await again()
  await waitFor(() =>
    expect(result.current.data?.sessions.id).toEqual(["there"]),
  )

  const kept = client
    .getQueriesData<{ activity: TraceActivity }>({ queryKey: ["traces"] })
    .map(([, held]) => held?.activity.sessions.id)
  expect(kept).toEqual([["here"], ["there"]])
})

it("takes no tools of an organization another tab moved to", async () => {
  const there = { ...testTools(), organization_id: "org-there" }
  const { client, result } = over([there], () =>
    useTraceActivityTools("me", T0, T0 + 1000),
  )
  const refreshed = vi.spyOn(client, "invalidateQueries")
  await waitFor(() => expect(result.current.isError).toBe(true))
  expect(result.current.data).toBeUndefined()
  expect(refreshed).toHaveBeenCalledWith({ queryKey: ORGANIZATION_CONTEXT })
})
