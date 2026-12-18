// @vitest-environment jsdom
import { readFileSync } from "node:fs"
import { join } from "node:path"
import { beforeAll, describe, expect, it } from "vitest"

import type { PanelView } from "../src/panel"

const posted: unknown[] = []

function render(view: Partial<PanelView>): void {
  const full: PanelView = {
    title: "tasks-app · Pi",
    subtitle: "",
    state: "waiting_approval",
    stateLabel: "Waiting for approval",
    reachability: "online",
    mode: "approval",
    modes: [{ value: "approval", label: "Approval", description: "" }],
    entries: [],
    isTurnRunning: true,
    canInterrupt: true,
    isClosed: false,
    isReviewPending: false,
    error: undefined,
    ...view,
  }
  window.dispatchEvent(new MessageEvent("message", { data: { type: "render", view: full } }))
}

beforeAll(() => {
  Object.assign(window, { acquireVsCodeApi: () => ({ postMessage: (message: unknown) => posted.push(message) }) })
  // biome-ignore lint/security/noGlobalEval: runs the panel's own script in the page, as the webview does
  window.eval(readFileSync(join(__dirname, "../media/panel.js"), "utf8"))
})

describe("the session panel", () => {
  it("tells the extension it is ready", () => {
    expect(posted).toContainEqual({ type: "ready" })
  })

  it("shows agent text as text, never as markup", () => {
    const hostile = '<img src=x onerror="alert(1)"><script>alert(2)</script>'
    render({
      entries: [
        { kind: "reply", key: "reply-1", text: hostile, isStreaming: false },
        { kind: "approval", key: "approval-a1", approvalId: "a1", tool: "bash", summary: hostile },
      ],
    })
    expect(document.querySelector("main img, main script")).toBeNull()
    expect(document.querySelector(".reply .text")?.textContent).toBe(hostile)
    expect(document.querySelector(".approval .summary")?.textContent).toBe(hostile)
  })

  it("sends a decision for the approval the button belongs to", () => {
    render({
      entries: [{ kind: "approval", key: "approval-a7", approvalId: "a7", tool: "bash", summary: "make test" }],
    })
    const approve = [...document.querySelectorAll<HTMLButtonElement>(".approval button")].find(
      (button) => button.textContent === "Approve",
    )
    approve?.click()
    expect(posted.at(-1)).toEqual({ type: "approve", approvalId: "a7" })
  })

  it("holds the composer while a turn runs", () => {
    render({ isTurnRunning: true })
    expect(document.querySelector<HTMLButtonElement>(".composer button")?.disabled).toBe(true)
    render({ isTurnRunning: false, state: "ready", canInterrupt: false })
    const input = document.querySelector<HTMLTextAreaElement>(".composer textarea")
    if (!input) throw new Error("no composer")
    input.value = "  Run the tests  "
    document.querySelector<HTMLFormElement>(".composer")?.requestSubmit()
    expect(posted.at(-1)).toEqual({ type: "send", text: "Run the tests" })
  })
})
