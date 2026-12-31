// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { createElement, type ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"

import { useSwitchOrganization } from "@/shared/api/organizations"
import { ORGANIZATION_CONTEXT } from "@/shared/api/queryKeys"
import {
  useModelSummariesBy,
  useRefusalsSince,
  useRefusedUsage,
  useWorkspaceSpendSummaries,
} from "@/shared/api/usage"
import { organizationContext } from "@/tests/fixtures"

afterEach(() => {
  vi.restoreAllMocks()
})

it("asks nothing more about a workspace of the organization it left", async () => {
  const LEFT = "11111111-1111-1111-1111-111111111111"
  const START = "2026-01-01T00:00:00Z"
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  client.setQueryData(
    ORGANIZATION_CONTEXT,
    organizationContext({
      workspaces: [
        { workspace_id: LEFT, name: "Left", role: "admin", inherited: true },
      ],
    }),
  )
  const reads: string[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.includes(`workspace_id=${LEFT}`)) reads.push(url)
    return Response.json(organizationContext())
  })
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children)
  const { result } = renderHook(
    () => {
      useRefusalsSince(START, LEFT)
      useWorkspaceSpendSummaries([LEFT], START, true)
      useRefusedUsage({ workspaceId: LEFT }, START, 5, true)
      useModelSummariesBy("provider", ["openai"], START, { workspaceId: LEFT })
      return useSwitchOrganization()
    },
    { wrapper },
  )
  await waitFor(() => expect(reads).toHaveLength(4))

  await act(() => result.current.mutateAsync("org-there"))

  // A refetch starts with the switch, so none is in flight once it settles.
  await waitFor(() => expect(client.isFetching()).toBe(0))
  expect(reads).toHaveLength(4)
})
