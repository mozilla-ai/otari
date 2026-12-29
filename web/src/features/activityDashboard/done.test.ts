import { describe, expect, it } from "vitest"
import { briefly, nounOf } from "./done"

const tool = (name: string, server: string | null = null) => ({ name, server })

describe("what a tool does", () => {
  it.each([
    [tool("Bash"), "command", "commands"],
    [tool("exec_command"), "command", "commands"],
    [tool("Grep"), "search", "searches"],
    [tool("MultiEdit"), "edit", "edits"],
    [tool("made_up"), "other action", "other actions"],
    // A server's tool is that server's, whatever its name is short for elsewhere.
    [tool("search", "notion"), "Notion call", "Notion calls"],
    [tool("read", "github"), "GitHub call", "GitHub calls"],
    [tool("mcp__github__list_issues", "github"), "GitHub call", "GitHub calls"],
    [
      tool("mcp__github__create_pull_request", "github"),
      "pull request",
      "pull requests",
    ],
    [
      tool("mcp__my-notes__find", "my-notes"),
      "My notes call",
      "My notes calls",
    ],
    [
      tool("mcp__claude_ai_Slack__send", "claude_ai_Slack"),
      "Slack call",
      "Slack calls",
    ],
    [
      tool("find", "0f8fad5b-d9cb-469f-a165-70867728950e"),
      "MCP call",
      "MCP calls",
    ],
  ])("is said in a word or two: %o", (one, single, several) => {
    expect(nounOf(one)).toEqual([single, several])
  })
})

describe("what was done", () => {
  const tools = [
    tool("Bash"),
    tool("exec_command"),
    tool("Read"),
    tool("Edit"),
    tool("ToolSearch"),
    tool("mcp__github__create_pull_request", "github"),
  ]

  it("adds up tools that do the same, and says one as one", () => {
    const counts = new Map([
      [0, 1200],
      [1, 34],
      [2, 1],
    ])
    expect(briefly(tools, counts)).toBe("1,234 commands, 1 read")
  })

  it("begins with what a person looks for, and has room for three", () => {
    const counts = new Map([
      [4, 90],
      [0, 50],
      [2, 7],
      [3, 2],
      [5, 1],
    ])
    expect(briefly(tools, counts)).toBe("1 pull request, 2 edits, 50 commands")
  })

  it("is empty where no tool ran", () => {
    expect(briefly(tools, new Map())).toBe("")
  })
})
