import { describe, expect, it } from "vitest"
import { ApiError } from "@/shared/api/client"
import type { ToolActivity } from "@/shared/api/playground"
import {
  appendErrorTurn,
  appendStreamDelta,
  foldToolActivity,
  patchLastAssistantTurn,
  shouldFollowToBottom,
  turnError,
  turnsForRegenerate,
  wireMessages,
} from "./playgroundTurns"
import type { ChatTurn } from "./playgroundTypes"

const question: ChatTurn = { role: "user", content: "hi" }
const answer: ChatTurn = { role: "assistant", content: "hello" }

describe("appendStreamDelta", () => {
  it("starts an assistant turn on the first fragment", () => {
    expect(appendStreamDelta([question], { content: "He" })).toEqual([
      question,
      { role: "assistant", content: "He", reasoning: undefined },
    ])
  })

  it("appends to the turn already in flight", () => {
    const started = appendStreamDelta([question], { content: "He" })
    expect(appendStreamDelta(started, { content: "llo" })[1]?.content).toBe(
      "Hello",
    )
  })

  it("accumulates content and reasoning independently", () => {
    let turns = appendStreamDelta([question], { reasoning: "think" })
    turns = appendStreamDelta(turns, { content: "answer" })
    turns = appendStreamDelta(turns, { reasoning: "ing" })
    expect(turns[1]).toMatchObject({
      content: "answer",
      reasoning: "thinking",
    })
  })

  it("never mutates the list it was given", () => {
    // The reason this is pure: two split-view panels fold their own streams at
    // once, and a mutation would make one panel's reducer visible in the other.
    const input = [question]
    appendStreamDelta(input, { content: "x" })
    expect(input).toEqual([question])
  })

  it("starts the assistant turn on a tool call that arrives before any text", () => {
    const turns = appendStreamDelta([question], {
      toolActivity: {
        type: "tool_call",
        id: "c1",
        name: "web_search",
        arguments: '{"query":"x"}',
      },
    })
    expect(turns[1]).toMatchObject({
      role: "assistant",
      content: "",
      toolCalls: [{ id: "c1", name: "web_search" }],
    })
    expect(turns[1]?.toolCalls?.[0]?.result).toBeUndefined()
  })
})

describe("foldToolActivity", () => {
  const call: ToolActivity = {
    type: "tool_call",
    id: "c1",
    name: "web_search",
    arguments: "{}",
  }
  const result = (overrides: Partial<ToolActivity> = {}): ToolActivity =>
    ({
      type: "tool_result",
      id: "c1",
      name: "web_search",
      content: "found it",
      isTruncated: false,
      isError: false,
      ...overrides,
    }) as ToolActivity

  it("fills the call a result belongs to, by id", () => {
    const second: ToolActivity = { ...call, id: "c2" } as ToolActivity
    let calls = foldToolActivity([], call)
    calls = foldToolActivity(calls, second)
    calls = foldToolActivity(calls, result({ id: "c2" }))
    expect(calls.map((c) => c.result)).toEqual([undefined, "found it"])
  })

  it("matches by name, earliest first, when the model sent no id", () => {
    const anonymous = { ...call, id: "" } as ToolActivity
    let calls = foldToolActivity([], anonymous)
    calls = foldToolActivity(calls, anonymous)
    calls = foldToolActivity(calls, result({ id: "", content: "one" }))
    calls = foldToolActivity(calls, result({ id: "", content: "two" }))
    expect(calls.map((c) => c.result)).toEqual(["one", "two"])
  })

  it("records a failed and a shortened result", () => {
    const calls = foldToolActivity(
      foldToolActivity([], call),
      result({ isError: true, isTruncated: true }),
    )
    expect(calls[0]).toMatchObject({ isError: true, isTruncated: true })
  })

  it("keeps a result whose call was never seen", () => {
    expect(foldToolActivity([], result())).toEqual([
      {
        id: "c1",
        name: "web_search",
        arguments: "",
        result: "found it",
        isError: false,
        isTruncated: false,
      },
    ])
  })

  it("never mutates the list it was given", () => {
    const input = foldToolActivity([], call)
    foldToolActivity(input, result())
    expect(input[0]?.result).toBeUndefined()
  })
})

describe("patchLastAssistantTurn", () => {
  it("replaces the trailing assistant turn", () => {
    const patched = patchLastAssistantTurn([question, answer], (last) => ({
      ...last,
      content: "patched",
    }))
    expect(patched[1]?.content).toBe("patched")
  })

  it("leaves a list ending in a question alone", () => {
    // A patch that arrives after a reset must not be written onto somebody's
    // own message.
    expect(patchLastAssistantTurn([question], () => answer)).toEqual([question])
  })
})

describe("appendErrorTurn", () => {
  const refused = { message: "Upstream refused", code: "" }

  it("attaches the failure to a partial reply, keeping what arrived", () => {
    const turns = appendErrorTurn(
      [question, { role: "assistant", content: "partial" }],
      refused,
    )
    expect(turns[1]).toEqual({
      role: "assistant",
      content: "partial",
      error: refused,
    })
  })

  it("adds a turn when nothing had streamed", () => {
    const turns = appendErrorTurn([question], refused)
    expect(turns[1]).toEqual({
      role: "assistant",
      content: "",
      error: refused,
    })
  })

  it("keeps the message out of the content", () => {
    // So a saved transcript does not store a gateway refusal as if the model
    // had said it.
    const [, errored] = appendErrorTurn([question], refused)
    expect(errored?.content).not.toContain("Upstream refused")
  })
})

describe("turnError", () => {
  it("keeps a refusal's status and code", () => {
    expect(
      turnError(new ApiError(402, "Insufficient funds", "insufficient_funds")),
    ).toEqual({
      message: "Insufficient funds",
      status: 402,
      code: "insufficient_funds",
    })
  })

  it("answers an empty code for a refusal without one", () => {
    expect(turnError(new ApiError(500, "Server error"))).toEqual({
      message: "Server error",
      status: 500,
      code: "",
    })
  })

  it("answers no status for a gateway that never answered", () => {
    expect(
      turnError(new ApiError(0, "Network error: could not reach the gateway.")),
    ).toMatchObject({ status: undefined, code: "" })
  })

  it("answers neither when the failure was not a refusal", () => {
    expect(turnError(new Error("Upstream refused"))).toEqual({
      message: "Upstream refused",
      status: undefined,
      code: "",
    })
  })
})

describe("turnsForRegenerate", () => {
  it("truncates back to the last question", () => {
    expect(turnsForRegenerate([question, answer])).toEqual([question])
  })

  it("drops every turn after that question", () => {
    const turns = [question, answer, { role: "user", content: "again" }, answer]
    expect(turnsForRegenerate(turns as ChatTurn[])).toEqual([
      question,
      answer,
      { role: "user", content: "again" },
    ])
  })

  it("returns an answer-only list unchanged, so the caller declines", () => {
    expect(turnsForRegenerate([answer])).toEqual([answer])
  })
})

describe("shouldFollowToBottom", () => {
  it("follows a question the reader just sent", () => {
    expect(
      shouldFollowToBottom({
        hasNewTurn: true,
        lastRole: "user",
        isPinnedToBottom: false,
      }),
    ).toBe(true)
  })

  it("does not follow a streamed token when they scrolled up to read", () => {
    expect(
      shouldFollowToBottom({
        hasNewTurn: false,
        lastRole: "assistant",
        isPinnedToBottom: false,
      }),
    ).toBe(false)
  })

  it("follows a streamed token when they are at the bottom", () => {
    expect(
      shouldFollowToBottom({
        hasNewTurn: false,
        lastRole: "assistant",
        isPinnedToBottom: true,
      }),
    ).toBe(true)
  })

  it("does not follow an answer that arrives while they are reading above", () => {
    // A new *assistant* turn is not a reason to jump: only their own question is.
    expect(
      shouldFollowToBottom({
        hasNewTurn: true,
        lastRole: "assistant",
        isPinnedToBottom: false,
      }),
    ).toBe(false)
  })
})

describe("wireMessages", () => {
  it("sends the role and the content and nothing else", () => {
    const turns: ChatTurn[] = [
      {
        role: "assistant",
        content: "hello",
        reasoning: "think",
        usage: {
          promptTokens: 1,
          completionTokens: 1,
          cachedTokens: 0,
          costUsd: 0,
          totalMs: 1,
          ttftMs: 1,
          tokensPerSecond: 1,
        },
      },
    ]
    expect(wireMessages(turns)).toEqual([
      { role: "assistant", content: "hello" },
    ])
  })

  it("sends a question's attachments as file parts after its text", () => {
    const turns: ChatTurn[] = [
      {
        role: "user",
        content: "Summarize this",
        attachments: [{ fileId: "file-1", filename: "report.pdf", bytes: 10 }],
      },
    ]
    expect(wireMessages(turns)).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize this" },
          { type: "file", file: { file_id: "file-1", filename: "report.pdf" } },
        ],
      },
    ])
  })

  it("leaves out a reply that failed before it said anything", () => {
    // The next request would carry an empty assistant message, which some
    // providers refuse, and a saved transcript would show a blank answer.
    const turns = appendErrorTurn([question], { message: "refused", code: "" })
    expect(wireMessages(turns)).toEqual([question])
  })
})
