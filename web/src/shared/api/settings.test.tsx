import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"
import { HOSTED_PROVIDERS, MODELS } from "./queryKeys"
import { useUpdateSettings } from "./settings"

afterEach(() => vi.restoreAllMocks())

function setup() {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response(JSON.stringify({ default_pricing: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }),
  )
  const client = new QueryClient()
  const invalidate = vi.spyOn(client, "invalidateQueries")
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const { result } = renderHook(() => useUpdateSettings(), { wrapper })
  const invalidated = () =>
    invalidate.mock.calls.map(([filters]) => filters?.queryKey?.[0])
  return { result, invalidated }
}

it("rereads the hosted providers once default pricing is on, since it serves their held models", async () => {
  const { result, invalidated } = setup()
  act(() => result.current.mutate({ default_pricing: true }))
  await waitFor(() => expect(result.current.isSuccess).toBe(true))
  expect(invalidated()).toContain(HOSTED_PROVIDERS)
  expect(invalidated()).toContain(MODELS)
})

it("leaves the hosted providers alone for a setting that does not serve anything", async () => {
  const { result, invalidated } = setup()
  act(() => result.current.mutate({ model_discovery: false }))
  await waitFor(() => expect(result.current.isSuccess).toBe(true))
  expect(invalidated()).not.toContain(HOSTED_PROVIDERS)
})
