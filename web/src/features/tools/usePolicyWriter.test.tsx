import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook } from "@testing-library/react"
import type { ReactNode } from "react"
import { describe, expect, it, vi } from "vitest"

import { usePolicyWriter } from "@/features/tools/usePolicyWriter"

interface Stored {
  a: string
  b: string
  readOnly: string
}
type Body = Pick<Stored, "a" | "b">

/** A server holding one row per name, whose writes can be held back. */
function fakeServer() {
  const rows: Record<string, Stored> = {}
  const puts: { row: string; body: Body }[] = []
  const gates: Promise<void>[] = []
  const get = (row: string) =>
    (rows[row] ??= { a: "a", b: "b", readOnly: "server" })
  return {
    rows,
    puts,
    get,
    /** Holds the next write back until the returned function is called. */
    holdNextPut() {
      let release = () => {}
      gates.push(
        new Promise<void>((resolve) => {
          release = resolve
        }),
      )
      return release
    },
    async put(row: string, body: Body) {
      puts.push({ row, body })
      await gates.shift()
      rows[row] = { ...get(row), ...body }
    },
  }
}

function setup(server = fakeServer()) {
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  /** One card over one row. */
  const open = (row: string) =>
    renderHook(
      () =>
        usePolicyWriter({
          row,
          read: async () => server.get(row),
          toBody: ({ a, b }: Stored) => ({ a, b }),
          put: (body) => server.put(row, body),
        }),
      { wrapper },
    )
  return { server, open }
}

describe("usePolicyWriter", () => {
  it("builds the second body from what the first write stored", async () => {
    const { server, open } = setup()
    const card = open("first")
    const release = server.holdNextPut()

    const one = card.result.current({ a: "A!" })
    const two = card.result.current({ b: "B!" })
    await vi.waitFor(() => expect(server.puts).toHaveLength(1))
    release()
    await act(() => Promise.all([one, two]))

    expect(server.puts.map((put) => put.body)).toEqual([
      { a: "A!", b: "b" },
      { a: "A!", b: "B!" },
    ])
  })

  it("carries a change somebody else made since the row was read", async () => {
    const { server, open } = setup()
    const card = open("first")
    await act(() => card.result.current({ a: "A!" }))

    server.rows.first = { ...server.rows.first, a: "elsewhere" }
    await act(() => card.result.current({ b: "B!" }))

    expect(server.puts.at(-1)?.body).toEqual({ a: "elsewhere", b: "B!" })
  })

  it("keeps the order of saves when the card is left and opened again", async () => {
    const { server, open } = setup()
    const first = open("first")
    const release = server.holdNextPut()
    const saves = [
      first.result.current({ a: "1" }),
      first.result.current({ a: "2" }),
    ]
    await vi.waitFor(() => expect(server.puts).toHaveLength(1))
    first.unmount()

    saves.push(open("first").result.current({ a: "3" }))
    release()
    await act(() => Promise.all(saves))

    expect(server.puts.map((put) => put.body.a)).toEqual(["1", "2", "3"])
  })

  it("does not hold one row's save behind another's", async () => {
    const { server, open } = setup()
    const [first, second] = [open("first"), open("second")]
    const release = server.holdNextPut()
    const slow = first.result.current({ a: "A!" })
    await vi.waitFor(() => expect(server.puts).toHaveLength(1))

    await act(() => second.result.current({ b: "B!" }))

    expect(server.rows.second).toMatchObject({ a: "a", b: "B!" })
    release()
    await act(() => slow)
  })

  it("keeps writing after one is refused", async () => {
    const server = fakeServer()
    const put = vi
      .spyOn(server, "put")
      .mockRejectedValueOnce(new Error("refused"))
    const card = setup(server).open("first")

    await act(() =>
      expect(card.result.current({ a: "A!" })).rejects.toThrow("refused"),
    )
    await act(() => card.result.current({ b: "B!" }))

    expect(put).toHaveBeenLastCalledWith("first", { a: "a", b: "B!" })
  })
})
