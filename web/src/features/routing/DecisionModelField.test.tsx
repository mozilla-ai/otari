import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { DecisionModelField } from "@/features/routing/DecisionModelField"
import { API_ROOT } from "@/shared/api/client"
import { renderWithRouter } from "@/tests/router"

// The picker a smart-routing policy uses. Two things are worth pinning down:
// the list is the deployment's stored decision models by name, and typing a
// selector the list does not carry stands, because a policy written in
// config.yml names one too and a read that failed must not lock the form.

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(models: unknown = { data: [] }, status = 200) {
  const fetchMock = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input) => {
      const url = new URL(String(input), "http://localhost")
      if (url.pathname === `${API_ROOT}/routing/decision-models`) {
        return jsonResponse(models, status)
      }
      return jsonResponse({ data: [] })
    })
  return fetchMock
}

async function renderField(onChange = vi.fn()) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  await renderWithRouter(
    <QueryClientProvider client={client}>
      <DecisionModelField value="" onChange={onChange} isRequired />
    </QueryClientProvider>,
    { url: "/" },
  )
  return onChange
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("DecisionModelField", () => {
  it("offers the stored decision models by selector", async () => {
    mockApi({
      data: [
        {
          provider: "typesafe",
          model: "jev-latest",
          selector: "typesafe:jev-latest",
          enabled: true,
        },
        {
          provider: "openrouter",
          model: "typesafe/jev-1.13",
          selector: "openrouter:typesafe/jev-1.13",
          enabled: false,
        },
      ],
    })
    const user = userEvent.setup()
    const onChange = await renderField()

    await user.type(
      screen.getByRole("combobox", { name: /decision model/i }),
      "jev",
    )
    await user.click(
      await screen.findByRole("option", {
        name: "openrouter:typesafe/jev-1.13 (openrouter)",
      }),
    )

    expect(onChange).toHaveBeenCalledWith("openrouter:typesafe/jev-1.13")
  })

  it("points at where a decision model is added when none is stored", async () => {
    mockApi()
    const user = userEvent.setup()
    await renderField()

    await user.click(screen.getByRole("combobox", { name: /decision model/i }))

    const link = await screen.findByRole("link", {
      name: "Subagent router page",
    })
    expect(link).toHaveAttribute("href", "/admin/recommender")
  })

  it("reports a typed selector the list does not carry", async () => {
    mockApi({ data: [] })
    const user = userEvent.setup()
    const onChange = await renderField()

    const box = screen.getByRole("combobox", { name: /decision model/i })
    await user.type(box, "local:openjev")
    await user.tab()

    await waitFor(() => expect(onChange).toHaveBeenCalledWith("local:openjev"))
  })

  it("still accepts a selector when the list could not be read", async () => {
    mockApi({ detail: "not found" })
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "not found" }, 404),
    )
    const user = userEvent.setup()
    const onChange = await renderField()

    expect(
      await screen.findByText(/could not be read\. Type the selector/),
    ).toBeInTheDocument()
    const box = screen.getByRole("combobox", { name: /decision model/i })
    await user.type(box, "typesafe:jev-latest")
    await user.tab()

    await waitFor(() =>
      expect(onChange).toHaveBeenCalledWith("typesafe:jev-latest"),
    )
  })

  it("narrows the list to what is typed", async () => {
    mockApi({
      data: [
        {
          provider: "typesafe",
          model: "jev-latest",
          selector: "typesafe:jev-latest",
          enabled: true,
        },
        {
          provider: "openrouter",
          model: "typesafe/jev-1.13",
          selector: "openrouter:typesafe/jev-1.13",
          enabled: false,
        },
      ],
    })
    const user = userEvent.setup()
    await renderField()

    await user.type(
      screen.getByRole("combobox", { name: /decision model/i }),
      "openrouter",
    )

    expect(
      await screen.findByRole("option", {
        name: "openrouter:typesafe/jev-1.13 (openrouter)",
      }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("option", { name: "typesafe:jev-latest (typesafe)" }),
    ).not.toBeInTheDocument()
  })

  it("says the list could not be read rather than that nothing is stored", async () => {
    mockApi({ detail: "boom" }, 500)
    const user = userEvent.setup()
    await renderField()

    await user.click(screen.getByRole("combobox", { name: /decision model/i }))

    expect(await screen.findByText(/could not be read\.$/)).toBeInTheDocument()
    expect(
      screen.queryByText(/No decision model is stored yet/),
    ).not.toBeInTheDocument()
  })
})
