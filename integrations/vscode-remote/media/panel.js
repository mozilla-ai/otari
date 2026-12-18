// The session panel. Everything the agent, the project or the gateway wrote
// arrives in `view` and is put on the page with textContent only.
;(() => {
  const vscode = acquireVsCodeApi()

  function el(tag, className, text) {
    const node = document.createElement(tag)
    if (className) node.className = className
    if (text !== undefined) node.textContent = text
    return node
  }

  function button(label, className, onClick) {
    const node = el("button", className, label)
    node.type = "button"
    node.addEventListener("click", onClick)
    return node
  }

  const header = el("header", "header")
  const heading = el("div", "heading")
  const title = el("h1", "title")
  const subtitle = el("div", "subtitle")
  heading.append(title, subtitle)
  const status = el("div", "status")
  const statePill = el("span", "pill")
  const runnerNote = el("span", "runner-note")
  status.append(statePill, runnerNote)
  const actions = el("div", "actions")
  const modeSelect = el("select", "mode")
  modeSelect.title = "Mode"
  modeSelect.addEventListener("change", () => vscode.postMessage({ type: "setMode", mode: modeSelect.value }))
  const reviewButton = button("Review changes", "secondary", () => vscode.postMessage({ type: "review" }))
  const interruptButton = button("Interrupt", "secondary", () => vscode.postMessage({ type: "interrupt" }))
  const closeButton = button("Close session", "secondary danger", () => vscode.postMessage({ type: "close" }))
  actions.append(modeSelect, reviewButton, interruptButton, closeButton)
  header.append(heading, status, actions)

  const banner = el("div", "banner")
  banner.setAttribute("role", "alert")
  const transcript = el("main", "transcript")
  transcript.setAttribute("aria-live", "polite")

  const composer = el("form", "composer")
  const input = el("textarea", "input")
  input.rows = 3
  input.placeholder = "Message the agent. Enter sends, Shift+Enter adds a line."
  const sendButton = el("button", "primary", "Send")
  sendButton.type = "submit"
  composer.append(input, sendButton)
  composer.addEventListener("submit", (event) => {
    event.preventDefault()
    send()
  })
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault()
      send()
    }
  })

  document.body.append(header, banner, transcript, composer)

  let current
  function send() {
    const text = input.value.trim()
    if (!text || !current || current.isTurnRunning || current.isClosed) return
    vscode.postMessage({ type: "send", text })
    input.value = ""
  }

  function entryNode(entry) {
    switch (entry.kind) {
      case "prompt": {
        const node = el("div", "entry prompt")
        node.append(el("div", "who", "You"), el("div", "text", entry.text))
        return node
      }
      case "reply": {
        const node = el("div", `entry reply${entry.isStreaming ? " streaming" : ""}`)
        node.append(el("div", "who", "Agent"), el("div", "text", entry.text))
        return node
      }
      case "tool": {
        const node = el("div", `entry tool ${entry.status}`)
        node.append(el("span", "tool-name", entry.tool))
        if (entry.summary) node.append(el("span", "tool-summary", entry.summary))
        node.append(el("span", "tool-status", { running: "running", done: "done", failed: "failed" }[entry.status]))
        return node
      }
      case "approval": {
        const node = el("div", `entry approval${entry.outcome ? ` ${entry.outcome}` : " waiting"}`)
        node.append(el("div", "approval-title", `Wants to run ${entry.tool}`), el("pre", "summary", entry.summary))
        if (entry.outcome) {
          node.append(
            el("div", "outcome", { approved: "Approved", denied: "Denied", expired: "Expired" }[entry.outcome]),
          )
        } else {
          const choices = el("div", "choices")
          choices.append(
            button("Approve", "primary", () => vscode.postMessage({ type: "approve", approvalId: entry.approvalId })),
            button("Deny", "secondary", () => vscode.postMessage({ type: "deny", approvalId: entry.approvalId })),
          )
          node.append(choices)
        }
        return node
      }
      case "review": {
        const node = el("div", "entry review")
        const where = [entry.branch, entry.head ? entry.head.slice(0, 12) : null].filter(Boolean).join(" @ ")
        node.append(el("div", "review-title", where ? `Changes on ${where}` : "Changes"))
        if (entry.files.length === 0) {
          node.append(el("div", "muted", "No changes."))
        } else {
          const list = el("ul", "files")
          for (const file of entry.files) {
            const item = el("li")
            item.append(el("span", `file-status ${file.status}`, file.status.replace("_", " ")))
            const name = file.previous_path ? `${file.previous_path} → ${file.path}` : file.path
            item.append(el("span", "file-path", name))
            if (file.insertions != null || file.deletions != null) {
              item.append(
                el("span", "added", `+${file.insertions ?? 0}`),
                el("span", "removed", `-${file.deletions ?? 0}`),
              )
            }
            list.append(item)
          }
          node.append(list)
        }
        if (entry.moreFiles > 0) node.append(el("div", "muted", `and ${entry.moreFiles} more files`))
        if (entry.hasDiff) {
          node.append(button("Open diff", "secondary", () => vscode.postMessage({ type: "openDiff", key: entry.key })))
        }
        if (entry.isDiffTruncated) node.append(el("div", "muted", "The diff was cut short."))
        return node
      }
      case "note":
        return el("div", `entry note${entry.isFailure ? " failure" : ""}`, entry.text)
      default:
        return el("div", "entry note", "")
    }
  }

  function render(view) {
    current = view
    title.textContent = view.title
    subtitle.textContent = view.subtitle
    statePill.textContent = view.stateLabel
    statePill.className = `pill ${view.state ?? ""}`
    runnerNote.textContent =
      view.reachability && view.reachability !== "online" && !view.isClosed ? `Runner ${view.reachability}` : ""

    modeSelect.replaceChildren(
      ...view.modes.map((mode) => {
        const option = el("option", undefined, mode.label)
        option.value = mode.value
        option.title = mode.description
        return option
      }),
    )
    if (view.mode) modeSelect.value = view.mode
    modeSelect.title = view.modes.find((mode) => mode.value === view.mode)?.description ?? "Mode"
    modeSelect.disabled = view.isClosed || view.modes.length < 2
    reviewButton.disabled = view.isClosed || view.isReviewPending
    reviewButton.textContent = view.isReviewPending ? "Reviewing…" : "Review changes"
    interruptButton.hidden = !view.canInterrupt
    closeButton.disabled = view.isClosed

    banner.textContent = view.error ?? ""
    banner.hidden = !view.error

    const atBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 40
    transcript.replaceChildren(...view.entries.map(entryNode))
    if (view.entries.length === 0) {
      transcript.append(el("div", "empty", view.state ? "Send a message to start the first turn." : "Loading…"))
    }
    if (atBottom) transcript.scrollTop = transcript.scrollHeight

    const canSend = !view.isClosed && !view.isTurnRunning && view.state !== undefined
    input.disabled = view.isClosed
    sendButton.disabled = !canSend
    input.placeholder = view.isClosed
      ? "This session is closed."
      : view.isTurnRunning
        ? "The agent is working. You can send once the turn ends."
        : "Message the agent. Enter sends, Shift+Enter adds a line."
  }

  window.addEventListener("message", (event) => {
    if (event.data && event.data.type === "render") render(event.data.view)
  })
  vscode.postMessage({ type: "ready" })
})()
