import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { OrganizationProviderAccessPage } from "@/features/organization/OrganizationProviderAccessPage"
import { organizationContext } from "@/tests/fixtures"

const LISTS = {
  allowed_providers: null,
  blocked_providers: [],
  allowed_vendors: null,
  blocked_vendors: [],
}

function renderPage(role: string) {
  const filterCalls: { method: string; body: unknown }[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    const body =
      typeof init?.body === "string" ? JSON.parse(init.body) : undefined
    if (url.includes("/organizations/me/provider-filters")) {
      filterCalls.push({ method, body })
      return Response.json({ ...LISTS, ...body })
    }
    if (url.includes("/catalog/provider-filters/preview")) {
      return Response.json({
        kept_models: 65,
        total_models: 100,
        providers: [
          {
            name: "mistral",
            display_name: "Mistral",
            sources: ["hosted"],
            model_count: 35,
          },
        ],
        vendors: [],
      })
    }
    return Response.json(organizationContext({ role }))
  })
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <OrganizationProviderAccessPage />
    </QueryClientProvider>,
  )
  return filterCalls
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("OrganizationProviderAccessPage", () => {
  it("is titled once and saves a blocked provider for the organization", async () => {
    const calls = renderPage("owner")
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "Mistral AI" }),
    )
    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() =>
      expect(calls.filter((call) => call.method === "PUT")).toEqual([
        { method: "PUT", body: { ...LISTS, blocked_providers: ["mistral"] } },
      ]),
    )
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(
      screen.getAllByRole("heading", { name: "Model & provider access" }),
    ).toHaveLength(1)
  })

  it("tells a member who sets it, and reads no lists", async () => {
    const calls = renderPage("member")

    expect(
      await screen.findByText(/is set by an owner or admin/),
    ).toBeInTheDocument()
    expect(screen.queryByText("Restriction mode")).toBeNull()
    expect(calls).toEqual([])
  })
})
