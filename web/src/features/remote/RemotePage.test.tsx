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
  const created: unknown[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    if (url.endsWith(`${API_ROOT}/remote/sessions`)) {
      if (init?.method !== "POST") return json(sessions)
      const request = JSON.parse(String(init.body))
      created.push(request)
      return json(remoteSession({ ...request, state: "created" }), 201)
    }
    if (url.endsWith(`${API_ROOT}/remote/runners`)) return json(runners)
    return json({ detail: "Not found" }, 404)
  })
  return created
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
        /Start one here, or from a terminal with otari remote start/,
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

  it("starts a session with Pi on an online runner and opens it", async () => {
    const created = mockApi(
      [],
      [
        remoteRunner({
          id: "rr_old",
          label: "old desk",
          reachability: "offline",
        }),
        remoteRunner({
          agents: [
            {
              agent: "fake",
              label: "Fake agent",
              capabilities: {
                interrupt: true,
                approvals: false,
                resume: false,
                steer: false,
              },
            },
            ...remoteRunner().agents,
          ],
        }),
      ],
    )
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "Start session" }),
    )
    const dialog = await screen.findByRole("dialog")
    await userEvent.type(
      within(dialog).getByRole("textbox", { name: "Model" }),
      "qwen2.5:7b",
    )
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Start session" }),
    )

    expect(await screen.findByTestId("location")).toHaveTextContent(
      `/remote/${SESSION_ID}`,
    )
    expect(created).toEqual([
      {
        runner_id: "rr_laptop",
        project_id: "otari",
        agent: "pi",
        model: "qwen2.5:7b",
        mode: "approval",
      },
    ])
  })

  it("asks for a mode only for an agent that can hold a tool call", async () => {
    const created = mockApi(
      [],
      [
        remoteRunner({
          agents: [
            {
              agent: "fake",
              label: "Fake agent",
              capabilities: {
                interrupt: true,
                approvals: false,
                resume: false,
                steer: false,
              },
            },
          ],
        }),
      ],
    )
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "Start session" }),
    )
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).queryByRole("button", { name: /Mode/ })).toBeNull()
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Start session" }),
    )

    await screen.findByTestId("location")
    expect(created).toEqual([
      expect.objectContaining({ agent: "fake", mode: null }),
    ])
  })

  it("starts a session in the mode chosen", async () => {
    const created = mockApi([], [remoteRunner()])
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "Start session" }),
    )
    const dialog = await screen.findByRole("dialog")
    await userEvent.click(within(dialog).getByRole("button", { name: /Mode/ }))
    await userEvent.click(await screen.findByRole("option", { name: /^Plan/ }))
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Start session" }),
    )

    await screen.findByTestId("location")
    expect(created).toEqual([
      expect.objectContaining({ agent: "pi", mode: "plan" }),
    ])
  })

  it("offers no start while no runner is online", async () => {
    mockApi([], [remoteRunner({ reachability: "stale" })])
    await renderPage()

    await screen.findByText("Not reporting")
    expect(screen.getByRole("button", { name: "Start session" })).toBeDisabled()
  })
})
