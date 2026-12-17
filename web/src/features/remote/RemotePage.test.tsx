import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { RemoteRunner, RemoteSession } from "@/client"
import { API_ROOT } from "@/shared/api/client"
import { remoteRunner, remoteSession, SESSION_ID } from "@/tests/remoteFixtures"
import { LocationProbe, renderWithRouter } from "@/tests/router"

import { RemotePage } from "./RemotePage"

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(sessions: RemoteSession[], runners: RemoteRunner[]) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.endsWith(`${API_ROOT}/remote/sessions`)) return json(sessions)
    if (url.endsWith(`${API_ROOT}/remote/runners`)) return json(runners)
    return json({ detail: "Not found" }, 404)
  })
}

async function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <QueryClientProvider client={client}>
      <RemotePage />
    </QueryClientProvider>,
    {
      url: "/remote",
      routes: [{ path: "/remote/$sessionId", element: <LocationProbe /> }],
    },
  )
}

afterEach(() => vi.restoreAllMocks())

describe("RemotePage", () => {
  it("lists each session with its agent, state and runner", async () => {
    mockApi(
      [
        remoteSession({ state: "running", model: "qwen2.5:7b" }),
        remoteSession({ id: "rs_other", project_id: "docs", state: "closed" }),
      ],
      [remoteRunner()],
    )
    await renderPage()

    const table = await screen.findByRole("grid", { name: "Remote sessions" })
    const rows = within(table).getAllByRole("row").slice(1)
    expect(within(rows[0]).getByText("otari")).toBeInTheDocument()
    expect(within(rows[0]).getByText("pi · qwen2.5:7b")).toBeInTheDocument()
    expect(within(rows[0]).getByText("Working")).toBeInTheDocument()
    expect(await within(rows[0]).findByText("laptop")).toBeInTheDocument()
    expect(within(rows[1]).getByText("Closed")).toBeInTheDocument()
  })

  it("lists each runner with what it offers", async () => {
    mockApi([], [remoteRunner({ reachability: "stale" })])
    await renderPage()

    const table = await screen.findByRole("grid", { name: "Remote runners" })
    expect(await within(table).findByText("Not reporting")).toBeInTheDocument()
    expect(within(table).getByText("otari, docs")).toBeInTheDocument()
    expect(within(table).getByText("Pi on Otari")).toBeInTheDocument()
  })

  it("says how to start when there is nothing yet", async () => {
    mockApi([], [])
    await renderPage()

    expect(
      await screen.findByText(
        /Start one from a terminal with otari remote start/,
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText("No runners yet. Connect one with otari runner start."),
    ).toBeInTheDocument()
  })

  it("opens a session from its row", async () => {
    mockApi([remoteSession()], [remoteRunner()])
    await renderPage()

    const table = await screen.findByRole("grid", { name: "Remote sessions" })
    await userEvent.click(await within(table).findByText("otari"))

    expect(await screen.findByTestId("location")).toHaveTextContent(
      `/remote/${SESSION_ID}`,
    )
  })
})
