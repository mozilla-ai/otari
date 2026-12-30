import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"

import { useRoutingRows } from "@/features/routing/useRoutingRows"
import { API_ROOT } from "@/shared/api/client"
import { CHAIN, mockApi, policy } from "@/tests/routing"

afterEach(() => {
  vi.restoreAllMocks()
})

it("counts the lists as unread once a refetch fails, though it keeps the rows", async () => {
  mockApi([policy("fast", CHAIN)])
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const { result } = renderHook(() => useRoutingRows(), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  })
  await waitFor(() => expect(result.current.isRead).toBe(true))

  const answer = vi.mocked(globalThis.fetch).getMockImplementation()!
  vi.mocked(globalThis.fetch).mockImplementation(async (input, init) =>
    String(input).includes(`${API_ROOT}/routing/policies`)
      ? Response.json({ detail: "List unavailable" }, { status: 503 })
      : answer(input, init),
  )
  await act(() => client.invalidateQueries())

  await waitFor(() => expect(result.current.error).toBeTruthy())
  expect(result.current.rows.map((row) => row.name)).toContain("fast")
  expect(result.current.isRead).toBe(false)
})
