import { describe, expect, it } from "vitest"

import { SseParser } from "../src/sse"

describe("SseParser", () => {
  it("reads the gateway's messages and drops its keepalives", () => {
    const parser = new SseParser()
    expect(parser.push(': keepalive\n\nid: 3\ndata: {"a":1}\n\n')).toEqual([{ id: "3", data: '{"a":1}' }])
  })

  it("joins a message split across chunks, at any byte", () => {
    const parser = new SseParser()
    const stream = 'id: 7\ndata: {"text":"hi"}\n\nid: 8\ndata: {"text":"there"}\n\n'
    const messages = [...stream].flatMap((char) => parser.push(char))
    expect(messages).toEqual([
      { id: "7", data: '{"text":"hi"}' },
      { id: "8", data: '{"text":"there"}' },
    ])
  })

  it("accepts CRLF line breaks split between chunks", () => {
    const parser = new SseParser()
    expect(parser.push("data: one\r")).toEqual([])
    expect(parser.push("\n\r\n")).toEqual([{ id: undefined, data: "one" }])
  })

  it("joins several data lines with a newline", () => {
    const parser = new SseParser()
    expect(parser.push("data: a\ndata: b\n\n")).toEqual([{ id: undefined, data: "a\nb" }])
  })
})
