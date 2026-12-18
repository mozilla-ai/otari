import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { API_ROOT, defaultQueryRetry } from "@/shared/api/client"
import { jsonResponse, mockApi } from "@/tests/activity"
import { organizationMember } from "@/tests/fixtures"
import { teamUsers, useShowUserColumn, useTeamUsers } from "./teamUsers"

afterEach(() => {
  vi.restoreAllMocks()
})

const alice = organizationMember({
  user_id: "alice-user",
  attribution_user_id: "alice",
})
const bob = organizationMember({
  organization_member_id: "om-bob",
  user_id: "bob-user",
  attribution_user_id: "bob",
})
const page = (members: (typeof alice)[], count = members.length) => ({
  data: members,
  count,
})

describe("teamUsers", () => {
  it("is not a team with one member", () => {
    expect(teamUsers(page([alice]), false)).toMatchObject({
      isResolved: true,
      isTeam: false,
    })
  })

  it("is a team with two active members", () => {
    expect(teamUsers(page([alice, bob]), false).isTeam).toBe(true)
  })

  it("does not count an invitation or a removed member", () => {
    const invited = { ...bob, status: "invited" }
    const suspended = { ...bob, status: "suspended" }
    expect(teamUsers(page([alice, invited]), false).isTeam).toBe(false)
    expect(teamUsers(page([alice, suspended]), false).isTeam).toBe(false)
  })

  it("is a team when the page cannot rule one out", () => {
    expect(teamUsers(page([alice], 11), false).isTeam).toBe(true)
  })

  it("is unresolved until the probe answers or fails", () => {
    expect(teamUsers(undefined, false)).toMatchObject({
      isResolved: false,
      isTeam: false,
    })
  })

  it("keeps the surfaces when the roster cannot be read", () => {
    expect(teamUsers(undefined, true)).toMatchObject({
      isResolved: true,
      isTeam: true,
    })
  })

  it("finds someone other than the viewer, and no one without a viewer", () => {
    const users = teamUsers(page([alice]), false, "alice")
    expect(users.hasOthers(["alice", null, undefined])).toBe(false)
    expect(users.hasOthers(["alice", "gone-user"])).toBe(true)
    expect(teamUsers(page([alice]), false).hasOthers(["gone-user"])).toBe(false)
  })
})

function wrapper() {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: defaultQueryRetry, retryDelay: 1 },
    },
  })
  return ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
}

function answerMembers(answer: () => Response) {
  const { mock } = mockApi({ members: [alice] })
  const fallback = mock.getMockImplementation() as typeof fetch
  mock.mockImplementation(async (input, init) =>
    String(input).includes(`${API_ROOT}/organizations/me/members`)
      ? answer()
      : fallback(input, init),
  )
}

describe("useTeamUsers", () => {
  it("reads one small page, not the whole roster", async () => {
    const { calls } = mockApi({ members: [alice, bob] })
    const { result } = renderHook(() => useTeamUsers(), {
      wrapper: wrapper(),
    })
    await waitFor(() => expect(result.current.isResolved).toBe(true))
    const reads = calls.filter((call) =>
      call.url.includes("/organizations/me/members"),
    )
    expect(reads).toHaveLength(1)
    expect(
      new URL(reads[0].url, "http://localhost").searchParams.get("limit"),
    ).toBe("10")
  })

  it("does not call a retried failure a team before the retry answers", async () => {
    let attempts = 0
    answerMembers(() => {
      attempts += 1
      return attempts === 1
        ? jsonResponse({ detail: "down" }, 503)
        : jsonResponse({ data: [alice], count: 1 })
    })
    const seen: string[] = []
    const { result } = renderHook(
      () => {
        const team = useTeamUsers()
        seen.push(`${team.isResolved}/${team.isTeam}`)
        return team
      },
      { wrapper: wrapper() },
    )
    await waitFor(() => expect(result.current.isResolved).toBe(true))
    expect(attempts).toBe(2)
    expect(result.current.isTeam).toBe(false)
    expect(seen).not.toContain("true/true")
  })

  it("fails open at once on a refusal, which is not retried", async () => {
    let attempts = 0
    answerMembers(() => {
      attempts += 1
      return jsonResponse({ detail: "no" }, 403)
    })
    const { result } = renderHook(() => useTeamUsers(), {
      wrapper: wrapper(),
    })
    await waitFor(() => expect(result.current.isTeam).toBe(true))
    expect(attempts).toBe(1)
  })

  it("fails open once the retries are spent", async () => {
    let attempts = 0
    answerMembers(() => {
      attempts += 1
      return jsonResponse({ detail: "down" }, 503)
    })
    const { result } = renderHook(() => useTeamUsers(), {
      wrapper: wrapper(),
    })
    await waitFor(() => expect(result.current.isTeam).toBe(true))
    expect(attempts).toBe(3)
  })
})

describe("useShowUserColumn", () => {
  const rowsOf = (...ids: string[]) => ids
  function mount(initial: Parameters<typeof useShowUserColumn>) {
    mockApi({ members: [alice], callerId: "alice" })
    return renderHook(
      (args: Parameters<typeof useShowUserColumn>) =>
        useShowUserColumn(...args),
      { wrapper: wrapper(), initialProps: initial },
    )
  }
  const scope = (name: string, isPlaceholder = false) => ({
    scope: name,
    isPlaceholder,
  })

  it("stays on while paging within a scope", async () => {
    const { result, rerender } = mount([rowsOf("alice", "gone"), scope("a")])
    await waitFor(() => expect(result.current).toBe(true))
    rerender([rowsOf("alice"), scope("a")])
    expect(result.current).toBe(true)
  })

  it("starts over when the scope changes", async () => {
    const { result, rerender } = mount([rowsOf("alice", "gone"), scope("a")])
    await waitFor(() => expect(result.current).toBe(true))
    rerender([rowsOf("alice"), scope("b")])
    expect(result.current).toBe(false)
  })

  it("ignores rows kept from the previous query", async () => {
    const { result, rerender } = mount([rowsOf("alice"), scope("a")])
    await waitFor(() => expect(result.current).toBe(false))
    rerender([rowsOf("alice", "gone"), scope("b", true)])
    expect(result.current).toBe(false)
    rerender([rowsOf("alice", "gone"), scope("b")])
    expect(result.current).toBe(true)
  })

  it("holds its last answer while the next query's rows are pending", async () => {
    const { result, rerender } = mount([rowsOf("alice", "gone"), scope("a")])
    await waitFor(() => expect(result.current).toBe(true))
    rerender([rowsOf("alice"), scope("b", true)])
    expect(result.current).toBe(true)
    rerender([rowsOf("alice"), scope("b")])
    expect(result.current).toBe(false)
  })
})
