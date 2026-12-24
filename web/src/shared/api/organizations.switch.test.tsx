import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"
import * as apiClient from "@/shared/api/client"
import {
  useOrganizationMembers,
  useSwitchOrganization,
} from "@/shared/api/organizations"
import { organizationContext } from "@/tests/fixtures"

afterEach(() => {
  vi.restoreAllMocks()
})

it("drops a read the left organization answers after the switch", async () => {
  let answer: (page: unknown) => void = () => {}
  let reads = 0
  vi.spyOn(apiClient, "apiFetch").mockImplementation((input) => {
    if (String(input) === "/organizations/me/switch") {
      return Promise.resolve(organizationContext() as never)
    }
    reads += 1
    return reads === 1
      ? (new Promise((resolve) => {
          answer = resolve
        }) as never)
      : Promise.resolve({ data: [], count: 0 } as never)
  })
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  // Read for a page nobody opened, and let go before it answers.
  const warmed = renderHook(() => useOrganizationMembers(), { wrapper })
  await waitFor(() => expect(reads).toBe(1))
  warmed.unmount()

  const { result } = renderHook(() => useSwitchOrganization(), { wrapper })
  await act(() => result.current.mutateAsync("there"))
  await act(async () => answer({ data: [{ id: "left behind" }], count: 1 }))

  const page = renderHook(() => useOrganizationMembers(), { wrapper })
  await waitFor(() => expect(page.result.current.data).toEqual([]))
})
