/** One Server-Sent Events message: its `id` and its `data` lines joined. */
export interface SseMessage {
  id: string | undefined
  data: string
}

/**
 * Splits a text/event-stream into messages as its chunks arrive. Comment
 * lines, such as the gateway's keepalives, and messages without data are
 * dropped.
 */
export class SseParser {
  private buffer = ""
  private id: string | undefined
  private data: string[] = []

  push(chunk: string): SseMessage[] {
    this.buffer += chunk
    const messages: SseMessage[] = []
    let end = this.buffer.search(/\r\n|\r|\n/)
    while (end !== -1) {
      const line = this.buffer.slice(0, end)
      const breakLength = this.buffer.startsWith("\r\n", end) ? 2 : 1
      // A lone \r at the end of a chunk may be the first half of \r\n.
      if (breakLength === 1 && this.buffer[end] === "\r" && end === this.buffer.length - 1) break
      this.buffer = this.buffer.slice(end + breakLength)
      const message = this.line(line)
      if (message) messages.push(message)
      end = this.buffer.search(/\r\n|\r|\n/)
    }
    return messages
  }

  private line(line: string): SseMessage | undefined {
    if (line === "") {
      if (this.data.length === 0) return undefined
      const message = { id: this.id, data: this.data.join("\n") }
      this.data = []
      this.id = undefined
      return message
    }
    if (line.startsWith(":")) return undefined
    const colon = line.indexOf(":")
    const field = colon === -1 ? line : line.slice(0, colon)
    let value = colon === -1 ? "" : line.slice(colon + 1)
    if (value.startsWith(" ")) value = value.slice(1)
    if (field === "data") this.data.push(value)
    else if (field === "id") this.id = value
    return undefined
  }
}
