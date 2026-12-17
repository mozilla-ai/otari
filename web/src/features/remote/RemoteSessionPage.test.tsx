import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { RemoteEvent } from "@/client"
import { API_ROOT } from "@/shared/api/client"
import {
  answeredTurn,
  remoteEvents,
  remoteRunner,
  remoteSession,
  SESSION_ID,
} from "@/tests/remoteFixtures"
import { renderWithRouter } from "@/tests/router"

import { RemoteSessionPage } from "./RemoteSessionPage"

const SESSION_PATH = `${API_ROOT}/remote/sessions/${SESSION_ID}`

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

/** Serves the session and its events `pageSize` at a time, as the gateway pages them. */
function mockSession(events: RemoteEvent[], pageSize = 100) {
  const last = events.at(-1)?.sequence ?? 0
  const reads: number[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = new URL(String(input), "http://localhost")
    if (url.pathname === `${SESSION_PATH}/events`) {
      const after = Number(url.searchParams.get("after") ?? 0)
      reads.push(after)
      return json({
        events: events
          .filter((event) => event.sequence > after)
          .slice(0, pageSize),
        last_sequence: last,
      })
    }
    if (url.pathname === SESSION_PATH) {
      return json(remoteSession({ last_sequence: last }))
    }
    if (url.pathname === `${API_ROOT}/remote/runners`) {
      return json([remoteRunner()])
    }
    return json({ detail: "Not found" }, 404)
  })
  return reads
}

async function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <QueryClientProvider client={client}>
      <RemoteSessionPage sessionId={SESSION_ID} />
    </QueryClientProvider>,
    { url: `/remote/${SESSION_ID}` },
  )
}

afterEach(() => vi.restoreAllMocks())

describe("RemoteSessionPage", () => {
  it("replays the whole session, a page at a time", async () => {
    const reads = mockSession(
      remoteEvents([
        { type: "session.created" },
        { type: "session.ready" },
        ...answeredTurn("turn_1", "List the files", "README.md and src/"),
        {
          type: "tool.started",
          turn: "turn_2",
          payload: { call_id: "call_1", tool: "read", summary: "README.md" },
        },
        {
          type: "tool.completed",
          turn: "turn_2",
          payload: { call_id: "call_1", is_error: false },
        },
        { type: "session.closed" },
      ]),
      3,
    )
    await renderPage()

    const transcript = await screen.findByRole("list", { name: "Transcript" })
    expect(within(transcript).getByText("List the files")).toBeInTheDocument()
    expect(
      within(transcript).getByText("README.md and src/"),
    ).toBeInTheDocument()
    expect(within(transcript).getByText("read README.md")).toBeInTheDocument()
    expect(within(transcript).getByText("Session closed")).toBeInTheDocument()
    expect(reads).toEqual([0, 3, 6, 9])
    expect(await screen.findByText("pi on laptop")).toBeInTheDocument()
  })

  it("shows agent text as text, never as markup", async () => {
    const markup = '<img src="x" onerror="alert(1)"> **bold**'
    mockSession(remoteEvents(answeredTurn("turn_1", "Say something", markup)))
    await renderPage()

    expect(await screen.findByText(markup)).toBeInTheDocument()
    expect(document.querySelector("img")).toBeNull()
  })

  it("says so when the session is not the caller's", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      json({ detail: "Not found" }, 404),
    )
    await renderPage()

    expect(
      await screen.findByRole("heading", { name: "Session not found" }),
    ).toBeInTheDocument()
  })
})
