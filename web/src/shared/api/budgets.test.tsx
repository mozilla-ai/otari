import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useApiKeyCeiling, useUpdateBudget } from "@/shared/api/budgets"
import { API_ROOT } from "@/shared/api/client"
import { budget, scopedBudget } from "@/tests/fixtures"

// What saving a budget has to refresh elsewhere: a ceiling reads its limit and
// its figures through the budget row it points at.

function mockApi() {
  const reads = { ceiling: 0 }
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = (init?.method ?? "GET").toUpperCase()
    if (url.includes(`${API_ROOT}/scoped-budgets`)) {
      reads.ceiling += 1
      return Response.json([scopedBudget()])
    }
    if (method === "PATCH") {
      return Response.json(budget({ max_budget: 250 }))
    }
    return Response.json([])
  })
  return reads
}

function Harness() {
  const update = useUpdateBudget()
  useApiKeyCeiling("key-1")
  return (
    <button
      type="button"
      onClick={() => update.mutate({ id: "b-1", body: { max_budget: 250 } })}
    >
      save
    </button>
  )
}

describe("saving a budget", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("reads the ceilings again, since they carry its figures", async () => {
    const reads = mockApi()
    const client = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    })
    render(
      <QueryClientProvider client={client}>
        <Harness />
      </QueryClientProvider>,
    )
    await waitFor(() => expect(reads.ceiling).toBe(1))

    await userEvent.setup().click(screen.getByRole("button", { name: "save" }))

    await waitFor(() => expect(reads.ceiling).toBe(2))
  })
})
