import { QueryClient } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { refetchUnlessJustRead } from "@/shared/api/freshness"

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

it("shows an answer read moments ago without asking again", () => {
  expect(refetchUnlessJustRead(readQuery().query)).toBe(false)
})

it("asks again once the answer has aged", () => {
  const { query } = readQuery()
  vi.advanceTimersByTime(5_000)
  expect(refetchUnlessJustRead(query)).toBe(true)
})

it("asks again at once after a write invalidates the answer", async () => {
  const { client, query } = readQuery()
  await client.invalidateQueries({ queryKey: KEY })
  expect(refetchUnlessJustRead(query)).toBe(true)
})
