import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  useApiKeyCeiling,
  useUpdateBudget,
  useUpdateOrganizationBudget,
} from "@/shared/api/budgets"
import { API_ROOT } from "@/shared/api/client"
import { useOrganizationMembers } from "@/shared/api/organizations"
import { budget, scopedBudget } from "@/tests/fixtures"

// What saving a budget has to refresh elsewhere: a ceiling reads its limit and
// its figures through the budget row it points at.

function mockApi() {
  const reads = { ceiling: 0, roster: 0 }
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    if (url.includes(`${API_ROOT}/scoped-budgets`)) {
      reads.ceiling += 1
      return Response.json([scopedBudget()])
    }
    if (method === "GET" && url.includes("/organizations/me/members")) {
      reads.roster += 1
      return Response.json({ data: [], count: 0 })
    }
    if (method === "PATCH") {
      return Response.json(budget({ max_budget: 250 }))
    }
    return Response.json([])
  })
  return reads
}

function SaveButton({
  onSave,
}: {
  onSave: (input: { id: string; body: { max_budget: number } }) => void
}) {
  useApiKeyCeiling("key-1")
  useOrganizationMembers()
  return (
    <button
      type="button"
      onClick={() => onSave({ id: "b-1", body: { max_budget: 250 } })}
    >
      save
    </button>
  )
}

function DeploymentSurface() {
  return <SaveButton onSave={useUpdateBudget().mutate} />
}

function OrganizationSurface() {
  return <SaveButton onSave={useUpdateOrganizationBudget().mutate} />
}

describe("saving a budget", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it.each([
    ["deployment", DeploymentSurface],
    ["organization", OrganizationSurface],
  ] as const)(
    "reads the ceilings again on the %s surface, since they carry its figures",
    async (_surface, Surface) => {
      const reads = mockApi()
      const client = new QueryClient({
        defaultOptions: {
          queries: { retry: false },
          mutations: { retry: false },
        },
      })
      render(
        <QueryClientProvider client={client}>
          <Surface />
        </QueryClientProvider>,
      )
      await waitFor(() => expect(reads).toEqual({ ceiling: 1, roster: 1 }))

      await userEvent
        .setup()
        .click(screen.getByRole("button", { name: "save" }))

      await waitFor(() => expect(reads).toEqual({ ceiling: 2, roster: 2 }))
    },
  )
})
