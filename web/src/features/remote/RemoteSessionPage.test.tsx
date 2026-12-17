import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { RemoteEvent, RemoteSessionState } from "@/client"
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

interface Gateway {
  /** The `after` of each page read. */
  reads: number[]
  /** The `after` of each stream opened. */
  follows: number[]
  /** Each command the page sent. */
  commands: Record<string, unknown>[]
  /** Sends events down the open stream, the way the gateway frames them. */
  push: (events: RemoteEvent[]) => void
}

/**
 * The gateway for one session: its snapshot, its events a page at a time, a
 * stream that stays open until the test pushes to it, and a command queue
 * that accepts everything unless `refuse` says otherwise.
 */
function mockGateway({
  events,
  state = "ready",
  pageSize = 100,
  refuse,
}: {
  events: RemoteEvent[]
  state?: RemoteSessionState
  pageSize?: number
  refuse?: { status: number; detail: string }
}): Gateway {
  const encoder = new TextEncoder()
  const streams: ReadableStreamDefaultController<Uint8Array>[] = []
  const gateway: Gateway = {
    reads: [],
    follows: [],
    commands: [],
    push: (pushed) => {
      for (const event of pushed) {
        const frame = `id: ${event.sequence}\ndata: ${JSON.stringify(event)}\n\n`
        // Split mid-frame, as a network read may.
        streams.at(-1)?.enqueue(encoder.encode(frame.slice(0, 10)))
        streams.at(-1)?.enqueue(encoder.encode(frame.slice(10)))
      }
    },
  }
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = new URL(String(input), "http://localhost")
    const after = Number(url.searchParams.get("after") ?? 0)
    if (url.pathname === `${SESSION_PATH}/events/stream`) {
      gateway.follows.push(after)
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          streams.push(controller)
          controller.enqueue(encoder.encode(": keepalive\n\n"))
          init?.signal?.addEventListener("abort", () =>
            controller.error(new DOMException("Aborted", "AbortError")),
          )
        },
      })
      return new Response(body, {
        headers: { "Content-Type": "text/event-stream" },
      })
    }
    if (url.pathname === `${SESSION_PATH}/events`) {
      gateway.reads.push(after)
      return json({
        events: events
          .filter((event) => event.sequence > after)
          .slice(0, pageSize),
        last_sequence: events.at(-1)?.sequence ?? 0,
      })
    }
    if (url.pathname === `${SESSION_PATH}/commands`) {
      const command = JSON.parse(String(init?.body)) as Record<string, unknown>
      gateway.commands.push(command)
      if (refuse) return json({ detail: refuse.detail }, refuse.status)
      return json(
        {
          command_id: command.command_id,
          kind: command.kind,
          status: "queued",
          error: null,
          created_at: "2026-12-17T09:00:00Z",
        },
        202,
      )
    }
    if (url.pathname === SESSION_PATH) {
      return json(remoteSession({ state }))
    }
    if (url.pathname === `${API_ROOT}/remote/runners`) {
      return json([remoteRunner()])
    }
    return json({ detail: "Not found" }, 404)
  })
  return gateway
}

async function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <QueryClientProvider client={client}>
      <main>
        <RemoteSessionPage sessionId={SESSION_ID} />
      </main>
    </QueryClientProvider>,
    { url: `/remote/${SESSION_ID}` },
  )
}

const READY = remoteEvents([
  { type: "session.created" },
  { type: "session.ready" },
])

afterEach(() => vi.restoreAllMocks())

describe("RemoteSessionPage", () => {
  it("replays the whole session, a page at a time", async () => {
    const gateway = mockGateway({
      events: remoteEvents([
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
      state: "closed",
      pageSize: 3,
    })
    await renderPage()

    const transcript = await screen.findByRole("list", { name: "Transcript" })
    expect(within(transcript).getByText("List the files")).toBeInTheDocument()
    expect(
      within(transcript).getByText("README.md and src/"),
    ).toBeInTheDocument()
    expect(within(transcript).getByText("read README.md")).toBeInTheDocument()
    expect(within(transcript).getByText("Session closed")).toBeInTheDocument()
    expect(gateway.reads).toEqual([0, 3, 6, 9])
    expect(await screen.findByText("pi on laptop")).toBeInTheDocument()
    // A closed session has nothing more to follow or to say.
    expect(gateway.follows).toEqual([])
    expect(screen.queryByRole("textbox", { name: "Message" })).toBeNull()
  })

  it("shows agent text as text, never as markup", async () => {
    const markup = '<img src="x" onerror="alert(1)"> **bold**'
    mockGateway({
      events: remoteEvents(answeredTurn("turn_1", "Say something", markup)),
    })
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

  it("follows the session from the last event it read", async () => {
    const gateway = mockGateway({ events: READY })
    await renderPage()
    await waitFor(() => expect(gateway.follows).toEqual([2]))

    gateway.push(
      remoteEvents(answeredTurn("turn_1", "Hi", "Hello from the agent"), 3),
    )

    const transcript = await screen.findByRole("list", { name: "Transcript" })
    expect(
      await within(transcript).findByText("Hello from the agent"),
    ).toBeInTheDocument()
    expect(within(transcript).getAllByText("Hi")).toHaveLength(1)
  })

  it("sends a message with Enter and clears the composer", async () => {
    const gateway = mockGateway({ events: READY })
    await renderPage()

    const composer = await screen.findByRole("textbox", { name: "Message" })
    await userEvent.type(composer, "Run the tests{Enter}")

    await waitFor(() => expect(composer).toHaveValue(""))
    expect(gateway.commands).toEqual([
      {
        kind: "message",
        command_id: expect.stringMatching(/^cmd_[0-9a-f]{32}$/),
        text: "Run the tests",
      },
    ])
  })

  it("offers to interrupt the running turn instead of sending", async () => {
    const [started, delta] = answeredTurn("turn_1", "Write an essay", "Once")
    const gateway = mockGateway({
      events: [...READY, ...remoteEvents([started, delta], 3)],
      state: "running",
    })
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "Interrupt" }),
    )

    await waitFor(() =>
      expect(gateway.commands).toEqual([
        { kind: "interrupt", command_id: expect.stringMatching(/^cmd_/) },
      ]),
    )
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull()
  })

  it("closes the session once confirmed", async () => {
    const gateway = mockGateway({ events: READY })
    await renderPage()

    await userEvent.click(
      await screen.findByRole("button", { name: "Close session" }),
    )
    expect(gateway.commands).toEqual([])
    await userEvent.click(screen.getByRole("button", { name: "Close session" }))

    await waitFor(() =>
      expect(gateway.commands).toEqual([
        { kind: "close", command_id: expect.stringMatching(/^cmd_/) },
      ]),
    )
  })

  it("shows the gateway's refusal and keeps what was typed", async () => {
    mockGateway({
      events: READY,
      refuse: {
        status: 409,
        detail:
          "A turn is running or queued; interrupt it or wait for it to end",
      },
    })
    await renderPage()

    const composer = await screen.findByRole("textbox", { name: "Message" })
    await userEvent.type(composer, "Another one{Enter}")

    expect(
      await screen.findByText(/A turn is running or queued/),
    ).toBeInTheDocument()
    expect(composer).toHaveValue("Another one")
  })

  it("keeps the newest text in view until the reader scrolls back", async () => {
    const scrolled = vi.spyOn(Element.prototype, "scrollIntoView")
    const gateway = mockGateway({ events: READY })
    await renderPage()
    await waitFor(() => expect(gateway.follows).toEqual([2]))

    gateway.push(remoteEvents(answeredTurn("turn_1", "Hi", "Hello"), 3))
    await screen.findByText("Hello")
    expect(scrolled).toHaveBeenCalled()

    const main = screen.getByRole("main")
    Object.defineProperties(main, {
      scrollHeight: { value: 2000 },
      clientHeight: { value: 500 },
      scrollTop: { value: 0, writable: true },
    })
    main.dispatchEvent(new Event("scroll"))
    scrolled.mockClear()
    gateway.push(remoteEvents(answeredTurn("turn_2", "More", "Even more"), 8))

    await screen.findByText("Even more")
    expect(scrolled).not.toHaveBeenCalled()
  })
})
