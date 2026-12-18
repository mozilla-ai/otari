import { describe, expect, it, vi } from "vitest"

import { ApiError, encryptedOrLocal, gatewayUrlProblem, RemoteApi } from "../src/api"
import { SessionFeed } from "../src/feed"
import type { RemoteEvent, Session } from "../src/types"

describe("gatewayUrlProblem", () => {
  it("takes an http or https URL without credentials", () => {
    expect(gatewayUrlProblem("https://otari.example.com")).toBeUndefined()
    expect(gatewayUrlProblem(" http://192.168.1.20:8000/ ")).toBeUndefined()
    expect(gatewayUrlProblem("otari.example.com")).toBeDefined()
    expect(gatewayUrlProblem("ftp://otari.example.com")).toBeDefined()
    expect(gatewayUrlProblem("https://user:secret@otari.example.com")).toBeDefined()
  })
})

describe("encryptedOrLocal", () => {
  it("allows https anywhere and http only on this machine", () => {
    expect(encryptedOrLocal("https://otari.example.com")).toBe(true)
    expect(encryptedOrLocal("http://localhost:8000")).toBe(true)
    expect(encryptedOrLocal("http://127.0.0.1:8000")).toBe(true)
    expect(encryptedOrLocal("http://[::1]:8000")).toBe(true)
    expect(encryptedOrLocal("http://192.168.1.20:8000")).toBe(false)
    expect(encryptedOrLocal("http://localhost.example.com")).toBe(false)
    expect(encryptedOrLocal("not a url")).toBe(false)
  })
})

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

function stream(text: string): Response {
  return new Response(text, { status: 200, headers: { "Content-Type": "text/event-stream" } })
}

const SESSION: Session = {
  id: "s1",
  runner_id: "rn_1",
  runner_reachability: "online",
  project_id: "tasks-app",
  agent: "pi",
  model: null,
  state: "ready",
  mode: "approval",
  last_sequence: 0,
  created_at: "2026-12-18T10:00:00Z",
  updated_at: "2026-12-18T10:00:00Z",
}

function sseEvent(sequence: number, type: RemoteEvent["type"], payload: object): string {
  const event = {
    event_id: `e${sequence}`,
    session_id: "s1",
    sequence,
    occurred_at: "2026-12-18T10:00:00Z",
    type,
    payload,
  }
  return `id: ${sequence}\ndata: ${JSON.stringify(event)}\n\n`
}

describe("RemoteApi", () => {
  it("sends the key as a bearer token and a fresh command id with each command", async () => {
    const fetchImpl = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
      json({ command_id: "x", kind: "message", status: "queued", error: null, created_at: "" }, 202),
    )
    const api = new RemoteApi("http://localhost:8000/", "sk-test", fetchImpl as typeof fetch)
    await api.send("s 1", { kind: "message", text: "hi" })
    await api.send("s 1", { kind: "message", text: "hi" })

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe("http://localhost:8000/api/v1/remote/sessions/s%201/commands")
    expect(init?.headers).toMatchObject({ Authorization: "Bearer sk-test" })
    const first = JSON.parse(String(init?.body))
    const second = JSON.parse(String(fetchImpl.mock.calls[1]?.[1]?.body))
    expect(first).toMatchObject({ kind: "message", text: "hi" })
    expect(first.command_id).toMatch(/^[A-Za-z0-9_-]{8,64}$/)
    expect(second.command_id).not.toBe(first.command_id)
  })

  it("turns the gateway's refusal into an ApiError with its detail", async () => {
    const api = new RemoteApi("http://localhost:8000", "k", (async () =>
      json({ detail: "A turn is already running." }, 409)) as typeof fetch)
    await expect(api.send("s1", { kind: "message", text: "hi" })).rejects.toEqual(
      new ApiError(409, "A turn is already running."),
    )
  })

  it("reads events a page at a time up to the latest sequence", async () => {
    const pages = [
      { events: [{ sequence: 1 }, { sequence: 2 }], last_sequence: 3 },
      { events: [{ sequence: 3 }], last_sequence: 4 },
    ]
    const fetchImpl = vi.fn(async (_url: string | URL | Request) => json(pages.shift()))
    const api = new RemoteApi("http://localhost:8000", "k", fetchImpl as typeof fetch)
    const events = await api.events("s1")
    expect(events.map((item) => item.sequence)).toEqual([1, 2, 3])
    expect(String(fetchImpl.mock.calls[1][0])).toContain("after=2")
  })
})

describe("SessionFeed", () => {
  it("reconnects from the last event it has after the stream drops, and stops at session.closed", async () => {
    const urls: string[] = []
    const responses = [
      () => stream(sseEvent(1, "session.ready", {}) + sseEvent(2, "turn.started", { command_id: "c1", text: "go" })),
      () => {
        throw new TypeError("network down")
      },
      () => stream(sseEvent(2, "turn.started", { command_id: "c1", text: "go" }) + sseEvent(3, "session.closed", {})),
    ]
    const fetchImpl = vi.fn(async (url: string | URL | Request) => {
      const text = String(url)
      if (!text.includes("/events/stream")) return json(SESSION)
      urls.push(text)
      const next = responses.shift()
      if (!next) throw new Error("followed past the close")
      return next()
    })
    const api = new RemoteApi("http://localhost:8000", "k", fetchImpl as typeof fetch)
    const sleeps: number[] = []
    const feed = new SessionFeed(api, "s1", { changed: () => undefined, refused: () => undefined }, async (ms) => {
      sleeps.push(ms)
    })
    await feed.run()
    feed.dispose()

    expect(feed.events.map((item) => item.sequence)).toEqual([1, 2, 3])
    expect(urls.map((url) => new URL(url).searchParams.get("after"))).toEqual(["0", "2", "2"])
    expect(sleeps).toEqual([1000])
  })

  it("stops for good when the gateway refuses the key", async () => {
    const fetchImpl = vi.fn(async (url: string | URL | Request) =>
      String(url).includes("/events/stream") ? json({ detail: "Invalid API key" }, 401) : json(SESSION),
    )
    const refused = vi.fn()
    const feed = new SessionFeed(
      new RemoteApi("http://localhost:8000", "k", fetchImpl as typeof fetch),
      "s1",
      { changed: () => undefined, refused },
      async () => undefined,
    )
    await feed.run()
    expect(refused).toHaveBeenCalledWith(new ApiError(401, "Invalid API key"))
  })
})
