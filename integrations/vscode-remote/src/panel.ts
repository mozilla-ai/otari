import * as vscode from "vscode"

import { ApiError, type RemoteApi } from "./api"
import { SessionFeed } from "./feed"
import {
  MODE_DESCRIPTIONS,
  MODE_LABELS,
  runningTurnOf,
  STATE_LABELS,
  type TranscriptEntry,
  transcriptOf,
  visible,
} from "./transcript"
import type { AgentDescriptor, Command, Session, SessionMode } from "./types"

/** What the webview draws. Every string in it is rendered as text. */
export interface PanelView {
  title: string
  subtitle: string
  state: Session["state"] | undefined
  stateLabel: string
  reachability: Session["runner_reachability"] | undefined
  mode: SessionMode | undefined
  modes: { value: SessionMode; label: string; description: string }[]
  entries: ShownEntry[]
  isTurnRunning: boolean
  canInterrupt: boolean
  isClosed: boolean
  isReviewPending: boolean
  error: string | undefined
}

type ReviewEntry = Extract<TranscriptEntry, { kind: "review" }>

/** A transcript entry as the webview gets it: a review's diff stays here, opened on request. */
export type ShownEntry = Exclude<TranscriptEntry, ReviewEntry> | (Omit<ReviewEntry, "diff"> & { hasDiff: boolean })

/** A message the webview sends. Each field is checked before it is used. */
type PanelMessage =
  | { type: "ready" }
  | { type: "send"; text: string }
  | { type: "approve"; approvalId: string }
  | { type: "deny"; approvalId: string }
  | { type: "interrupt" }
  | { type: "setMode"; mode: SessionMode }
  | { type: "review" }
  | { type: "close" }
  | { type: "openDiff"; key: string }

const MAX_MESSAGE_CHARS = 64_000
const MODES: readonly SessionMode[] = ["approval", "plan", "auto"]

export interface PanelHost {
  readonly extensionUri: vscode.Uri
  api(): RemoteApi | undefined
  sessionChanged(session: Session): void
  showDiff(sessionId: string, key: string, diff: string): Promise<void>
}

/** One session in an editor tab: its transcript, its approvals and a composer. */
export class SessionPanel implements vscode.Disposable {
  private static readonly open = new Map<string, SessionPanel>()

  static show(host: PanelHost, sessionId: string): void {
    const existing = SessionPanel.open.get(sessionId)
    if (existing) {
      existing.panel.reveal()
      return
    }
    const api = host.api()
    if (!api) return
    SessionPanel.open.set(sessionId, new SessionPanel(host, api, sessionId))
  }

  static isVisible(sessionId: string): boolean {
    return SessionPanel.open.get(sessionId)?.panel.visible ?? false
  }

  static closeAll(): void {
    for (const panel of [...SessionPanel.open.values()]) panel.panel.dispose()
  }

  private readonly panel: vscode.WebviewPanel
  private readonly feed: SessionFeed
  private readonly disposables: vscode.Disposable[] = []
  private agent: AgentDescriptor | undefined
  private error: string | undefined
  private pendingReview: string | undefined
  private reported: Session | undefined
  private renderTimer: ReturnType<typeof setTimeout> | undefined

  private constructor(
    private readonly host: PanelHost,
    private readonly api: RemoteApi,
    private readonly sessionId: string,
  ) {
    const media = vscode.Uri.joinPath(host.extensionUri, "media")
    this.panel = vscode.window.createWebviewPanel("otariRemote.session", "Otari session", vscode.ViewColumn.Active, {
      enableScripts: true,
      localResourceRoots: [media],
    })
    this.panel.iconPath = vscode.Uri.joinPath(media, "otari-color.svg")
    this.panel.webview.html = this.html(media)
    this.panel.onDidDispose(() => this.dispose(), null, this.disposables)
    this.panel.webview.onDidReceiveMessage((message: unknown) => void this.receive(message), null, this.disposables)
    this.feed = new SessionFeed(api, sessionId, {
      changed: () => this.changed(),
      refused: (error) => this.fail(error.message),
    })
    void this.start()
  }

  dispose(): void {
    SessionPanel.open.delete(this.sessionId)
    clearTimeout(this.renderTimer)
    this.feed.dispose()
    for (const disposable of this.disposables) disposable.dispose()
  }

  private async start(): Promise<void> {
    try {
      const session = await this.api.session(this.sessionId)
      this.feed.session = session
      const runners = await this.api.runners()
      this.agent = runners
        .find((runner) => runner.id === session.runner_id)
        ?.agents.find((agent) => agent.agent === session.agent)
      this.feed.events.push(...(await this.api.events(this.sessionId)))
      this.changed()
      await this.feed.run()
    } catch (error) {
      this.fail(error instanceof Error ? error.message : String(error))
    }
  }

  private changed(): void {
    const session = this.feed.session
    if (session && session !== this.reported) {
      this.reported = session
      this.panel.title = `${session.project_id} · ${this.agent?.label ?? session.agent}`
      this.host.sessionChanged(session)
    }
    clearTimeout(this.renderTimer)
    this.renderTimer = setTimeout(() => this.render(), 30)
  }

  private fail(message: string): void {
    this.error = message
    this.render()
  }

  private view(): PanelView {
    const session = this.feed.session
    const events = this.feed.events
    const entries = transcriptOf(events)
    const isTurnRunning = runningTurnOf(events) !== undefined
    const canHold = this.agent?.capabilities.approvals ?? true
    return {
      title: session ? `${session.project_id} · ${this.agent?.label ?? session.agent}` : "Loading session",
      subtitle: session?.model ?? "",
      state: session?.state,
      stateLabel: session ? STATE_LABELS[session.state] : "",
      reachability: session?.runner_reachability,
      mode: session?.mode,
      modes: (canHold ? MODES : (["auto"] as const)).map((value) => ({
        value,
        label: MODE_LABELS[value],
        description: MODE_DESCRIPTIONS[value],
      })),
      entries: entries.map(shown),
      isTurnRunning,
      canInterrupt: isTurnRunning && (this.agent?.capabilities.interrupt ?? true),
      isClosed: session?.state === "closed" || session?.state === "failed",
      isReviewPending:
        this.pendingReview !== undefined &&
        !events.some((event) => event.type === "workspace.reviewed" && event.payload.command_id === this.pendingReview),
      error: this.error === undefined ? undefined : visible(this.error),
    }
  }

  private render(): void {
    void this.panel.webview.postMessage({ type: "render", view: this.view() })
  }

  private async receive(raw: unknown): Promise<void> {
    const message = parseMessage(raw)
    if (!message) return
    if (message.type === "ready") {
      this.render()
      return
    }
    if (message.type === "openDiff") {
      const review = transcriptOf(this.feed.events).find(
        (entry) => entry.kind === "review" && entry.key === message.key,
      )
      if (review?.kind === "review") await this.host.showDiff(this.sessionId, review.key, review.diff)
      return
    }
    const command = this.commandFor(message)
    if (!command) return
    if (command.kind === "close") {
      const choice = await vscode.window.showWarningMessage(
        "Close this session? The agent stops and the session cannot take more messages.",
        { modal: true },
        "Close Session",
      )
      if (choice !== "Close Session") return
    }
    try {
      this.error = undefined
      const receipt = await this.api.send(this.sessionId, command)
      if (command.kind === "review") this.pendingReview = receipt.command_id
    } catch (error) {
      this.error =
        error instanceof ApiError && error.status === 409
          ? conflictMessage(command)
          : error instanceof Error
            ? error.message
            : String(error)
    }
    this.render()
  }

  /** The command `message` asks for, or undefined when it names nothing this session offers. */
  private commandFor(message: Exclude<PanelMessage, { type: "ready" | "openDiff" }>): Command | undefined {
    switch (message.type) {
      case "send":
        return { kind: "message", text: message.text }
      case "approve":
      case "deny": {
        const isWaiting = transcriptOf(this.feed.events).some(
          (entry) => entry.kind === "approval" && entry.approvalId === message.approvalId && !entry.outcome,
        )
        if (!isWaiting) return undefined
        return { kind: message.type, approval_id: message.approvalId }
      }
      case "interrupt":
        return { kind: "interrupt" }
      case "setMode":
        return this.view().modes.some((mode) => mode.value === message.mode)
          ? { kind: "set_mode", mode: message.mode }
          : undefined
      case "review":
        return { kind: "review" }
      case "close":
        return { kind: "close" }
    }
  }

  private html(media: vscode.Uri): string {
    const webview = this.panel.webview
    const nonce = crypto.randomUUID().replace(/-/g, "")
    const script = webview.asWebviewUri(vscode.Uri.joinPath(media, "panel.js"))
    const style = webview.asWebviewUri(vscode.Uri.joinPath(media, "panel.css"))
    const csp = ["default-src 'none'", `style-src ${webview.cspSource}`, `script-src 'nonce-${nonce}'`].join("; ")
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${style}">
<title>Otari session</title>
</head>
<body>
<script nonce="${nonce}" src="${script}"></script>
</body>
</html>`
  }
}

/** `entry` with every string it shows made visible. */
export function shown(entry: TranscriptEntry): ShownEntry {
  switch (entry.kind) {
    case "prompt":
    case "reply":
    case "note":
      return { ...entry, text: visible(entry.text) }
    case "tool":
      return { ...entry, tool: visible(entry.tool), summary: entry.summary === null ? null : visible(entry.summary) }
    case "approval":
      return { ...entry, tool: visible(entry.tool), summary: visible(entry.summary) }
    case "review": {
      const { diff, ...review } = entry
      return {
        ...review,
        branch: entry.branch === null ? null : visible(entry.branch),
        head: entry.head === null ? null : visible(entry.head),
        files: entry.files.map((file) => ({
          ...file,
          path: visible(file.path),
          previous_path: file.previous_path == null ? file.previous_path : visible(file.previous_path),
        })),
        hasDiff: diff.length > 0,
      }
    }
  }
}

function conflictMessage(command: Command): string {
  switch (command.kind) {
    case "message":
      return "The agent is still working. Wait for the turn to end, or interrupt it."
    case "interrupt":
      return "No turn is running."
    case "approve":
    case "deny":
      return "That approval is no longer waiting."
    case "review":
      return "A review is already on its way."
    default:
      return "The session cannot take that now."
  }
}

function parseMessage(raw: unknown): PanelMessage | undefined {
  if (typeof raw !== "object" || raw === null) return undefined
  const message = raw as Record<string, unknown>
  switch (message.type) {
    case "ready":
    case "interrupt":
    case "review":
    case "close":
      return { type: message.type }
    case "send": {
      const text = typeof message.text === "string" ? message.text.trim() : ""
      return text && text.length <= MAX_MESSAGE_CHARS ? { type: "send", text } : undefined
    }
    case "approve":
    case "deny":
      return typeof message.approvalId === "string" ? { type: message.type, approvalId: message.approvalId } : undefined
    case "setMode":
      return MODES.includes(message.mode as SessionMode)
        ? { type: "setMode", mode: message.mode as SessionMode }
        : undefined
    case "openDiff":
      return typeof message.key === "string" ? { type: "openDiff", key: message.key } : undefined
    default:
      return undefined
  }
}
