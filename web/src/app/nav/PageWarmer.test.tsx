import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { PageWarmer, useWarmChunks, useWarmRow } from "@/app/nav/PageWarmer"
import type { NavPath } from "@/app/nav/types"
import { isSpeculating } from "@/app/speculation"
import { refetchUnlessWarmed } from "@/shared/api/warmed"

const readKeys = vi.fn(async () => ["key"])
const readTools = vi.fn(async () => ["tool"])

const loadRouteChunk = vi.fn<(route: unknown) => Promise<void>>()

vi.mock("@tanstack/react-router", () => {
  const router = {
    routesByPath: { "/keys": { id: "/keys" }, "/models": { id: "/models" } },
    loadRouteChunk: (route: unknown) => loadRouteChunk(route),
  }
  return { useRouter: () => router }
})

vi.mock("@/app/nav/pageReads", () => ({
  PAGE_READS: {
    "/keys": async () => ({
      default: function KeysReads() {
        useQuery({ queryKey: ["keys"], queryFn: readKeys })
        return null
      },
    }),
    "/tools": async () => ({
      default: function ToolsReads() {
        useQuery({ queryKey: ["tools"], queryFn: readTools })
        return null
      },
    }),
    "/routing": async () => ({
      default: function BrokenReads() {
        throw new Error("a page's own hook threw")
      },
    }),
    "/models": async () => {
      throw new Error("the chunk is gone")
    },
  },
}))

function Row({ to }: { to: NavPath }) {
  return (
    <a href={to} {...useWarmRow(to)}>
      {to}
    </a>
  )
}

function draw(client = new QueryClient()) {
  render(
    <QueryClientProvider client={client}>
      <PageWarmer>
        <Row to="/keys" />
        <Row to="/tools" />
        <Row to="/routing" />
        <Row to="/models" />
      </PageWarmer>
    </QueryClientProvider>,
  )
  return client
}

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
})

it("reads a page once the pointer rests on its row, into the app's cache", async () => {
  const client = draw()
  fireEvent.pointerEnter(screen.getByText("/keys"))
  await wait(100)
  expect(readKeys).toHaveBeenCalledTimes(1)
  expect(client.getQueryData(["keys"])).toEqual(["key"])
})

it("reads nothing for a row the pointer only crosses", async () => {
  draw()
  fireEvent.pointerEnter(screen.getByText("/keys"))
  await wait(20)
  fireEvent.pointerLeave(screen.getByText("/keys"))
  await wait(1_000)
  expect(readKeys).not.toHaveBeenCalled()
})

it("reads at once on a press, which a touch opens with", async () => {
  draw()
  fireEvent.pointerDown(screen.getByText("/keys"))
  // The browser focuses a pressed link.
  fireEvent.focus(screen.getByText("/keys"))
  await wait(0)
  expect(readKeys).toHaveBeenCalledTimes(1)
})

it("reads nothing for the row of the page on screen", async () => {
  function OpenRow() {
    return <a {...useWarmRow("/keys", true)}>Open page</a>
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PageWarmer>
        <OpenRow />
      </PageWarmer>
    </QueryClientProvider>,
  )
  fireEvent.pointerEnter(screen.getByText("Open page"))
  await wait(1_000)
  expect(readKeys).not.toHaveBeenCalled()
})

it("spares the opened page a second read, and only the page it warmed", async () => {
  const client = new QueryClient({
    defaultOptions: { queries: { refetchOnMount: refetchUnlessWarmed } },
  })
  function Page() {
    useQuery({ queryKey: ["keys"], queryFn: readKeys })
    useQuery({ queryKey: ["tools"], queryFn: readTools })
    return null
  }
  client.setQueryData(["tools"], ["read by another page just now"])
  draw(client)
  fireEvent.pointerEnter(screen.getByText("/keys"))
  await wait(100)
  render(
    <QueryClientProvider client={client}>
      <Page />
    </QueryClientProvider>,
  )
  await wait(0)
  expect(readKeys).toHaveBeenCalledTimes(1)
  expect(readTools).toHaveBeenCalledTimes(1)
})

it("reads for keyboard focus as it does for the pointer", async () => {
  draw()
  fireEvent.focus(screen.getByText("/tools"))
  await wait(100)
  expect(readTools).toHaveBeenCalledTimes(1)
})

it("asks nothing for a page that is already cached", async () => {
  const client = new QueryClient()
  client.setQueryData(["keys"], ["old"], { updatedAt: 1 })
  draw(client)
  fireEvent.pointerEnter(screen.getByText("/keys"))
  await wait(100)
  expect(readKeys).not.toHaveBeenCalled()
})

it("lets go of a page nobody opened", async () => {
  const client = draw()
  const observers = () =>
    client
      .getQueryCache()
      .find({ queryKey: ["keys"] })
      ?.getObserversCount()
  fireEvent.pointerEnter(screen.getByText("/keys"))
  await wait(100)
  expect(observers()).toBe(1)
  await wait(5_000)
  expect(observers()).toBe(0)
})

it("keeps the page on screen when a read throws or its code is gone", async () => {
  const log = vi.spyOn(console, "error").mockImplementation(() => {})
  draw()
  for (const path of ["/routing", "/models", "/keys"]) {
    fireEvent.pointerEnter(screen.getByText(path))
    await wait(100)
    expect(screen.getByText("/tools")).toBeInTheDocument()
  }
  expect(readKeys).toHaveBeenCalledTimes(1)
  log.mockRestore()
})

it("loads each page's chunk in turn, and goes on past one that is gone", async () => {
  // Vite reloads the tab for a chunk that fails outside a speculation, so one
  // that fails last must still be inside it.
  const wasSpeculating: boolean[] = []
  loadRouteChunk.mockImplementation(async () => {
    await new Promise((resolve) => setTimeout(resolve, 50))
    wasSpeculating.push(isSpeculating())
    throw new Error("the chunk is gone")
  })
  function Rail() {
    useWarmChunks(["/models", "/keys"])
    return null
  }
  render(<Rail />)
  await wait(5_000)
  expect(loadRouteChunk.mock.calls).toEqual([
    [{ id: "/models" }],
    [{ id: "/keys" }],
  ])
  expect(wasSpeculating).toEqual([true, true])
  expect(isSpeculating()).toBe(false)
})
