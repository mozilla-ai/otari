import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"
import * as apiClient from "@/shared/api/client"
import {
  useOrganizationContext,
  useOrganizationMembers,
  useSwitchOrganization,
} from "@/shared/api/organizations"
import { ORGANIZATION_CONTEXT } from "@/shared/api/queryKeys"
import { readsAhead } from "@/shared/api/warmed"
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

function wrapperOf(client: QueryClient) {
  return ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
}

it("keeps nothing read ahead of a page nobody has opened", async () => {
  let reads = 0
  vi.spyOn(apiClient, "apiFetch").mockImplementation((input) => {
    if (String(input) === "/organizations/me/switch") {
      return Promise.resolve(organizationContext() as never)
    }
    reads += 1
    return reads === 1
      ? Promise.resolve(LEFT as never)
      : (new Promise(() => {}) as never)
  })
  const client = new QueryClient()
  const ahead = new QueryClient({
    queryCache: client.getQueryCache(),
    defaultOptions: { queries: { refetchOnMount: readsAhead } },
  })
  const hidden = renderHook(() => useOrganizationMembers(), {
    wrapper: wrapperOf(ahead),
  })
  await waitFor(() => expect(hidden.result.current.data).toEqual(LEFT.data))
  renderHook(() => useOrganizationMembers(false), {
    wrapper: wrapperOf(client),
  })
  const switcher = renderHook(() => useSwitchOrganization(), {
    wrapper: wrapperOf(client),
  })

  await act(() => switcher.result.current.mutateAsync("there"))

  const page = renderHook(() => useOrganizationMembers(), {
    wrapper: wrapperOf(client),
  })
  expect(page.result.current.data).toBeUndefined()
})

it("keeps the new organization when an older context read answers late", async () => {
  let answer: (context: unknown) => void = () => {}
  const left = organizationContext({ role: "owner" })
  const entered = organizationContext({ role: "viewer" })
  vi.spyOn(apiClient, "apiFetch").mockImplementation((input) =>
    String(input) === "/organizations/me/switch"
      ? Promise.resolve(entered as never)
      : (new Promise((resolve) => {
          answer = resolve
        }) as never),
  )
  const client = new QueryClient()
  client.setQueryData(ORGANIZATION_CONTEXT, left)
  const { result } = renderHook(
    () => ({
      context: useOrganizationContext(),
      switcher: useSwitchOrganization(),
    }),
    { wrapper: wrapperOf(client) },
  )
  act(() => {
    void client.refetchQueries({ queryKey: ORGANIZATION_CONTEXT })
  })

  await act(() => result.current.switcher.mutateAsync("there"))
  await act(async () => answer(left))

  expect(client.getQueryData(ORGANIZATION_CONTEXT)).toMatchObject({
    role: "viewer",
  })
})
