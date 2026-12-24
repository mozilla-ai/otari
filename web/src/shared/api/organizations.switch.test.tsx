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

const LEFT = { data: [{ id: "left behind" }], count: 1 }

/** Holds the first roster read; every later one answers an empty roster. */
function setUp() {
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
  const { result } = renderHook(() => useSwitchOrganization(), { wrapper })
  return {
    read: () => renderHook(() => useOrganizationMembers(), { wrapper }),
    reads: () => reads,
    answer: () => act(async () => answer(LEFT)),
    switchOrganization: () => act(() => result.current.mutateAsync("there")),
  }
}

it("drops a read nobody waits for that answers after the switch", async () => {
  const { read, reads, answer, switchOrganization } = setUp()
  const warmed = read()
  await waitFor(() => expect(reads()).toBe(1))
  warmed.unmount()

  await switchOrganization()
  await answer()

  const page = read()
  await waitFor(() => expect(page.result.current.data).toEqual([]))
})

it("asks again for a first read the switch overtakes", async () => {
  const { read, reads, answer, switchOrganization } = setUp()
  const page = read()
  await waitFor(() => expect(reads()).toBe(1))

  await switchOrganization()
  await answer()

  await waitFor(() => expect(page.result.current.data).toEqual([]))
})

it("shows no roster the left organization had answered", async () => {
  const { read, reads, answer, switchOrganization } = setUp()
  const left = read()
  await waitFor(() => expect(reads()).toBe(1))
  await answer()
  await waitFor(() => expect(left.result.current.data).toEqual(LEFT.data))
  left.unmount()

  await switchOrganization()

  const page = read()
  expect(page.result.current.data).toBeUndefined()
  await waitFor(() => expect(page.result.current.data).toEqual([]))
})
