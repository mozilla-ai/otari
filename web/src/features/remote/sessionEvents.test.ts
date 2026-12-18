import { describe, expect, it } from "vitest"

import { answeredTurn, remoteEvents } from "@/tests/remoteFixtures"

import {
  isReviewAnswered,
  runningTurnOf,
  transcriptOf,
  visible,
} from "./sessionEvents"

describe("transcriptOf", () => {
  it("shows a review where it arrived, and a failed one as a failure", () => {
    const events = remoteEvents([
      { type: "session.created" },
      { type: "session.ready" },
      {
        type: "workspace.reviewed",
        payload: {
          command_id: "cmd_review_1",
          branch: "main",
          files: [
            { path: "a.py", status: "added", insertions: 3, deletions: 0 },
          ],
          diff: "+x = 1\n",
        },
      },
      {
        type: "workspace.reviewed",
        payload: { command_id: "cmd_review_2", error: "not_a_repository" },
      },
    ])

    expect(transcriptOf(events)).toEqual([
      {
        kind: "review",
        key: "review-3",
        commandId: "cmd_review_1",
        branch: "main",
        head: null,
        files: [{ path: "a.py", status: "added", insertions: 3, deletions: 0 }],
        moreFiles: 0,
        diff: "+x = 1\n",
        isDiffTruncated: false,
      },
      {
        kind: "note",
        key: "note-4",
        text: "The review failed: not_a_repository",
        isFailure: true,
      },
    ])
    expect(isReviewAnswered(events, "cmd_review_2")).toBe(true)
    expect(isReviewAnswered(events, "cmd_review_3")).toBe(false)
  })

  it("shows each prompt and the agent's whole reply once", () => {
    const entries = transcriptOf(
      remoteEvents([
        { type: "session.created" },
        { type: "session.ready" },
        ...answeredTurn("turn_1", "List the files", "README.md and src/"),
        ...answeredTurn("turn_2", "Thanks", "You're welcome"),
      ]),
    )

    expect(
      entries.map((entry) => [entry.kind, "text" in entry && entry.text]),
    ).toEqual([
      ["prompt", "List the files"],
      ["reply", "README.md and src/"],
      ["prompt", "Thanks"],
      ["reply", "You're welcome"],
    ])
    expect(
      entries.some((entry) => entry.kind === "reply" && entry.isStreaming),
    ).toBe(false)
  })

  it("builds a reply from its deltas while the turn runs", () => {
    const [started, first, second] = answeredTurn("turn_1", "Hi", "Hello there")

    const entries = transcriptOf(remoteEvents([started, first, second]))

    expect(entries[1]).toMatchObject({
      kind: "reply",
      text: "Hello there",
      isStreaming: true,
    })
  })

  it("keeps what streamed when a turn is interrupted, and says so", () => {
    const [started, first] = answeredTurn(
      "turn_1",
      "Write an essay",
      "Once upon a time",
    )

    const entries = transcriptOf(
      remoteEvents([
        started,
        first,
        { type: "turn.interrupted", turn: "turn_1" },
      ]),
    )

    expect(entries.slice(1)).toMatchObject([
      { kind: "reply", text: "Once upo", isStreaming: false },
      { kind: "note", text: "Interrupted", isFailure: false },
    ])
  })

  it("marks a tool done or failed when it completes", () => {
    const entries = transcriptOf(
      remoteEvents([
        {
          type: "tool.started",
          turn: "turn_1",
          payload: { call_id: "call_1", tool: "read", summary: "README.md" },
        },
        {
          type: "tool.started",
          turn: "turn_1",
          payload: { call_id: "call_2", tool: "bash", summary: "ls missing" },
        },
        {
          type: "tool.completed",
          turn: "turn_1",
          payload: { call_id: "call_1", is_error: false },
        },
        {
          type: "tool.completed",
          turn: "turn_1",
          payload: { call_id: "call_2", is_error: true },
        },
      ]),
    )

    expect(entries).toMatchObject([
      { kind: "tool", tool: "read", summary: "README.md", status: "done" },
      { kind: "tool", tool: "bash", summary: "ls missing", status: "failed" },
    ])
  })

  it("notes failures and the end of the session", () => {
    const entries = transcriptOf(
      remoteEvents([
        {
          type: "turn.failed",
          turn: "turn_1",
          payload: { error: "agent_error" },
        },
        { type: "session.runner_lost" },
        { type: "session.failed", payload: { error: "runner_stopped" } },
        { type: "session.closed" },
      ]),
    )

    expect(entries).toMatchObject([
      { kind: "note", text: "The turn failed: agent_error", isFailure: true },
      { kind: "note", text: "The runner stopped reporting", isFailure: false },
      {
        kind: "note",
        text: "The session failed: runner_stopped",
        isFailure: true,
      },
      { kind: "note", text: "Session closed", isFailure: false },
    ])
  })
  it("shows a waiting tool call until the runner says how it ended", () => {
    const asked = {
      type: "approval.requested",
      turn: "turn_1",
      payload: {
        approval_id: "apr_1",
        tool: "bash",
        summary: "rm -rf build",
        expires_at: "2026-12-17T09:10:00Z",
      },
    } as const
    const waiting = transcriptOf(remoteEvents([asked]))
    const approved = transcriptOf(
      remoteEvents([
        asked,
        {
          type: "approval.resolved",
          turn: "turn_1",
          payload: { approval_id: "apr_1", outcome: "approved" },
        },
      ]),
    )

    expect(waiting).toEqual([
      {
        kind: "approval",
        key: "approval-apr_1",
        approvalId: "apr_1",
        tool: "bash",
        summary: "rm -rf build",
      },
    ])
    expect(approved[0]).toMatchObject({ outcome: "approved" })
  })

  it("leaves a call expired when its turn ends unanswered", () => {
    const entries = transcriptOf(
      remoteEvents([
        {
          type: "approval.requested",
          turn: "turn_1",
          payload: {
            approval_id: "apr_1",
            tool: "write",
            summary: "notes.md",
            expires_at: "2026-12-17T09:10:00Z",
          },
        },
        { type: "turn.interrupted", turn: "turn_1" },
      ]),
    )

    expect(entries[0]).toMatchObject({ kind: "approval", outcome: "expired" })
  })

  it("notes each mode switch", () => {
    const entries = transcriptOf(
      remoteEvents([
        { type: "session.mode_changed", payload: { mode: "plan" } },
      ]),
    )

    expect(entries).toEqual([
      expect.objectContaining({ kind: "note", text: "Switched to plan mode" }),
    ])
  })
})

describe("runningTurnOf", () => {
  it("knows which turn is still running", () => {
    const [started, delta] = answeredTurn("turn_2", "Go on", "More")
    const done = remoteEvents(answeredTurn("turn_1", "Hi", "Hello"))

    expect(runningTurnOf(done)).toBeUndefined()
    expect(runningTurnOf([...done, ...remoteEvents([started, delta], 6)])).toBe(
      "cmd_turn_2",
    )
    expect(
      runningTurnOf(
        remoteEvents([started, { type: "turn.interrupted", turn: "turn_2" }]),
      ),
    ).toBeUndefined()
  })
})

describe("visible", () => {
  it("marks control characters and direction overrides, and keeps tabs and newlines", () => {
    expect(visible("a\u202eb\u2066c\u001b[2Jd\te\nf")).toBe(
      "a\ufffdb\ufffdc\ufffd[2Jd\te\nf",
    )
  })
})
