// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { createElement, type ReactNode } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import {
  useCreateOrganizationPricing,
  useDeleteOrganizationPricing,
  useDeletePricing,
  useReplaceOrganizationPricing,
  useSetPricing,
} from "@/shared/api/pricing"
import {
  HOSTED_PROVIDERS,
  ORGANIZATION_PROVIDER_MODELS,
} from "@/shared/api/queryKeys"
import { useAutomaticFallbacks } from "@/shared/api/routing"

afterEach(() => {
  vi.restoreAllMocks()
})

function setup() {
  const client = new QueryClient()
  const invalidate = vi.spyOn(client, "invalidateQueries")
  vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
    Response.json({}),
  )
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children)
  const keys = () => invalidate.mock.calls.map(([filters]) => filters?.queryKey)
  return { wrapper, keys }
}

describe("deployment price writes", () => {
  it("refresh both provider model lists, which show the deployment's price", async () => {
    const { wrapper, keys } = setup()
    const { result } = renderHook(() => useSetPricing(), { wrapper })

    await act(() =>
      result.current.mutateAsync({
        model_key: "openai:gpt-4o",
        input_price_per_million: 1,
        output_price_per_million: 2,
      }),
    )

    expect(keys()).toEqual(
      expect.arrayContaining([
        [ORGANIZATION_PROVIDER_MODELS],
        [HOSTED_PROVIDERS, "models"],
      ]),
    )
  })

  it("refresh them when a price is deleted too", async () => {
    const { wrapper, keys } = setup()
    const { result } = renderHook(() => useDeletePricing(), { wrapper })

    await act(() =>
      result.current.mutateAsync({ kind: "model", modelKey: "openai:gpt-4o" }),
    )

    expect(keys()).toEqual(
      expect.arrayContaining([
        [ORGANIZATION_PROVIDER_MODELS],
        [HOSTED_PROVIDERS, "models"],
      ]),
    )
  })
})

const price = { input_price_per_million: 1, output_price_per_million: 2 }
const model = { ...price, model_key: "openai:gpt-4o" }

describe("the fallback list, which shows input prices", () => {
  it.each([
    {
      write: "a deployment price is set",
      use: () => {
        const { mutateAsync } = useSetPricing()
        return () => mutateAsync(model)
      },
    },
    {
      write: "a deployment price is deleted",
      use: () => {
        const { mutateAsync } = useDeletePricing()
        return () => mutateAsync({ kind: "model", modelKey: "openai:gpt-4o" })
      },
    },
    {
      write: "an organization rate is added",
      use: () => {
        const { mutateAsync } = useCreateOrganizationPricing()
        return () => mutateAsync({ ...model, effective_from: null })
      },
    },
    {
      write: "an organization rate is replaced",
      use: () => {
        const { mutateAsync } = useReplaceOrganizationPricing()
        return () =>
          mutateAsync({
            id: "override-1",
            body: { ...price, effective_from: "2026-01-01T00:00:00Z" },
          })
      },
    },
    {
      write: "an organization rate is deleted",
      use: () => {
        const { mutateAsync } = useDeleteOrganizationPricing()
        return () => mutateAsync("override-1")
      },
    },
  ])("is read again when $write", async ({ use }) => {
    const { wrapper } = setup()
    const { result } = renderHook(
      () => ({ fallbacks: useAutomaticFallbacks(), write: use() }),
      { wrapper },
    )
    const reads = () =>
      vi
        .mocked(fetch)
        .mock.calls.filter(([url]) =>
          String(url).includes("/automatic-fallbacks"),
        ).length
    await waitFor(() => expect(result.current.fallbacks.isSuccess).toBe(true))
    expect(reads()).toBe(1)

    await act(async () => {
      await result.current.write()
    })

    await waitFor(() => expect(reads()).toBe(2))
  })
})
