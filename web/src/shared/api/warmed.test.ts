import { QueryClient } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { markWarmed, refetchUnlessWarmed } from "@/shared/api/warmed"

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
