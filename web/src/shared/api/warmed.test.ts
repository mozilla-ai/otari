import { QueryClient, QueryObserver } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import {
  isReadOnScreen,
  markWarmed,
  readsAhead,
  refetchUnlessWarmed,
} from "@/shared/api/warmed"

const KEY = ["keys"]

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

function readQuery() {
  const client = new QueryClient()
  client.setQueryData(KEY, [])
  const query = client.getQueryCache().find({ queryKey: KEY })
  if (!query) throw new Error("no query")
  return { client, query }
}

it("asks again for an answer nothing warmed, however recent", () => {
  expect(refetchUnlessWarmed(readQuery().query)).toBe(true)
})

it("shows a warmed answer without asking twice, until it has aged", () => {
  const { query } = readQuery()
  markWarmed(query)
  expect(refetchUnlessWarmed(query)).toBe(false)
  vi.advanceTimersByTime(5_000)
  expect(refetchUnlessWarmed(query)).toBe(true)
})

it("asks again at once after a write invalidates the answer", async () => {
  const { client, query } = readQuery()
  markWarmed(query)
  await client.invalidateQueries({ queryKey: KEY })
  expect(refetchUnlessWarmed(query)).toBe(true)
})

const AHEAD = { refetchOnMount: readsAhead }
const SCREEN = {}
const DISABLED = { enabled: false }
const DISABLED_BY_QUERY = { enabled: () => false }

it.each([
  ["no observer", [], false],
  ["a read ahead", [AHEAD], false],
  ["a disabled observer", [DISABLED], false],
  [
    "a read ahead beside disabled ones",
    [AHEAD, DISABLED, DISABLED_BY_QUERY],
    false,
  ],
  ["a page on screen", [SCREEN], true],
  ["a page on screen beside a read ahead", [AHEAD, SCREEN], true],
])("counts a query held by %s as on screen: %#", (_, observers, expected) => {
  const { client, query } = readQuery()
  const stops = observers.map((options) =>
    new QueryObserver(client, { queryKey: KEY, ...options }).subscribe(
      () => {},
    ),
  )

  expect(isReadOnScreen(query)).toBe(expected)

  for (const stop of stops) stop()
})
