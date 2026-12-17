/**
 * Loaded into Pi by Otari Remote's runner (`pi --mode rpc -e pi_gate.ts`).
 *
 * Every tool call except Pi's reading tools waits for a confirm dialog that the runner answers
 * from the session's mode or its user. The runner owns the expiry, so the dialog has no timeout.
 * Without a client to answer, the call is refused.
 */

const READING_TOOLS = new Set(["read", "grep", "find", "ls"])
const SUMMARY_FIELDS = ["command", "path", "file_path", "pattern", "query", "url"]
const MAX_SUMMARY_CHARS = 500
// The runner treats a confirm dialog with this title as an approval request, and declines every other dialog.
const APPROVAL_TITLE = "otari-remote-approval"

// Pi's extension API types are not a dependency of this package.
type Pi = any

function summaryOf(input: unknown): string {
  if (input === null || typeof input !== "object") {
    return ""
  }
  for (const field of SUMMARY_FIELDS) {
    const value = (input as Record<string, unknown>)[field]
    if (typeof value === "string" && value.trim()) {
      return value.split(/\s+/).join(" ").trim().slice(0, MAX_SUMMARY_CHARS)
    }
  }
  return ""
}

export default function (pi: Pi) {
  pi.on("tool_call", async (event: { toolName: string; input: unknown }, ctx: Pi) => {
    if (READING_TOOLS.has(event.toolName)) {
      return undefined
    }
    if (!ctx.hasUI) {
      return { block: true, reason: "No Otari Remote client can approve this call." }
    }
    const request = JSON.stringify({ tool: event.toolName, summary: summaryOf(event.input) })
    const allowed = await ctx.ui.confirm(APPROVAL_TITLE, request)
    if (!allowed) {
      return {
        block: true,
        reason: "The user did not allow this call, or the session's mode refuses it. Do not retry it.",
      }
    }
    return undefined
  })
}
