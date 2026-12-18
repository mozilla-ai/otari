import * as vscode from "vscode"

import { encryptedOrLocal, gatewayUrlProblem, RemoteApi } from "./api"
import { SessionPanel } from "./panel"
import { MODE_DESCRIPTIONS, MODE_LABELS, STATE_LABELS, visible } from "./transcript"
import type { Runner, Session, SessionMode, SessionState } from "./types"

const KEY_SECRET = "otariRemote.key"
const REVIEW_SCHEME = "otari-review"
const POLL_MS = 15_000

export function activate(context: vscode.ExtensionContext): void {
  const remote = new Remote(context)
  context.subscriptions.push(
    remote,
    vscode.commands.registerCommand("otariRemote.signIn", () => remote.signIn()),
    vscode.commands.registerCommand("otariRemote.signOut", () => remote.signOut()),
    vscode.commands.registerCommand("otariRemote.refresh", () => remote.refresh()),
    vscode.commands.registerCommand("otariRemote.startSession", () => remote.startSession()),
    vscode.commands.registerCommand("otariRemote.openSession", (sessionId?: unknown) =>
      typeof sessionId === "string" ? remote.open(sessionId) : remote.pickSession(),
    ),
  )
  void remote.load()
}

export function deactivate(): void {
  SessionPanel.closeAll()
}

class Remote implements vscode.Disposable {
  private key: string | undefined
  private sessions: Session[] = []
  private readonly tree = new SessionTree()
  private readonly view = vscode.window.createTreeView("otariRemote.sessions", { treeDataProvider: this.tree })
  private readonly status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 50)
  private readonly reviews = new Map<string, string>()
  private readonly reviewChanged = new vscode.EventEmitter<vscode.Uri>()
  private readonly disposables: vscode.Disposable[] = []
  private timer: ReturnType<typeof setInterval> | undefined
  private waitingNotified = new Set<string>()

  constructor(private readonly context: vscode.ExtensionContext) {
    this.disposables.push(
      this.status,
      this.reviewChanged,
      this.view,
      vscode.workspace.registerTextDocumentContentProvider(REVIEW_SCHEME, {
        onDidChange: this.reviewChanged.event,
        provideTextDocumentContent: (uri) => this.reviews.get(uri.toString()) ?? "",
      }),
      vscode.workspace.onDidChangeConfiguration((event) => {
        if (event.affectsConfiguration("otariRemote")) {
          if (this.key !== undefined) this.view.description = gatewayName()
          SessionPanel.closeAll()
          void this.refresh()
        }
      }),
      context.secrets.onDidChange((event) => {
        if (event.key === KEY_SECRET) void this.load()
      }),
    )
  }

  dispose(): void {
    clearInterval(this.timer)
    for (const disposable of this.disposables) disposable.dispose()
  }

  async load(): Promise<void> {
    this.key = await this.context.secrets.get(KEY_SECRET)
    await vscode.commands.executeCommand("setContext", "otariRemote.signedIn", this.key !== undefined)
    this.view.description = this.key === undefined ? undefined : gatewayName()
    clearInterval(this.timer)
    if (this.key === undefined) {
      SessionPanel.closeAll()
      this.sessions = []
      this.tree.set([])
      this.status.hide()
      return
    }
    this.timer = setInterval(() => void this.refresh(true), POLL_MS)
    await this.refresh()
  }

  /** The API at the configured URL, or undefined after telling the user why there is none. */
  api(quiet = false): RemoteApi | undefined {
    if (this.key === undefined) return undefined
    const config = vscode.workspace.getConfiguration("otariRemote")
    const url = config.get<string>("url", "http://localhost:8000")
    if (!config.get<boolean>("allowHttp", false) && !encryptedOrLocal(url)) {
      if (!quiet) {
        void vscode.window
          .showErrorMessage(
            `${url} is plain HTTP on another machine, so the key would cross the network unencrypted. Use https, or turn on Otari Remote: Allow Http.`,
            "Open Settings",
          )
          .then((choice) => {
            if (choice) void vscode.commands.executeCommand("workbench.action.openSettings", "otariRemote")
          })
      }
      return undefined
    }
    return new RemoteApi(url, this.key)
  }

  /** Asks for the gateway and a key, checks them against the gateway, then keeps both. */
  async signIn(): Promise<void> {
    const config = vscode.workspace.getConfiguration("otariRemote")
    const entered = await vscode.window.showInputBox({
      title: "Otari Remote: Connect to Gateway (1/2)",
      prompt: "The URL of your Otari gateway.",
      value: config.get<string>("url", "http://localhost:8000"),
      ignoreFocusOut: true,
      validateInput: gatewayUrlProblem,
    })
    if (!entered) return
    const url = entered.trim().replace(/\/+$/, "")
    let allowHttp = config.get<boolean>("allowHttp", false)
    if (!allowHttp && !encryptedOrLocal(url)) {
      const choice = await vscode.window.showWarningMessage(
        `${url} is plain HTTP on another machine, so your key would cross the network unencrypted.`,
        { modal: true, detail: "Allow it only on a network you trust, such as your own Wi-Fi. Prefer https." },
        "Allow Plain HTTP",
      )
      if (choice !== "Allow Plain HTTP") return
      allowHttp = true
    }
    const entry = await vscode.window.showInputBox({
      title: "Otari Remote: Connect to Gateway (2/2)",
      prompt: `An API key with the remote:control scope on ${url}. It is kept in VS Code's secret storage.`,
      password: true,
      ignoreFocusOut: true,
    })
    const key = entry?.trim()
    if (!key) return
    try {
      await new RemoteApi(url, key).sessions()
    } catch (error) {
      void vscode.window.showErrorMessage(`Could not connect to ${url}: ${messageOf(error)}`)
      return
    }
    // The settings first: each change refreshes with the key in hand, so it must already be this one.
    this.key = key
    if (allowHttp !== config.get<boolean>("allowHttp", false)) {
      await config.update("allowHttp", allowHttp, vscode.ConfigurationTarget.Global)
    }
    await config.update("url", url, vscode.ConfigurationTarget.Global)
    await this.context.secrets.store(KEY_SECRET, key)
    await this.load()
  }

  async signOut(): Promise<void> {
    await this.context.secrets.delete(KEY_SECRET)
    await this.load()
  }

  async refresh(quiet = false): Promise<void> {
    const api = this.api(quiet)
    if (!api) return
    try {
      this.sessions = await api.sessions()
      this.tree.set(this.sessions)
      this.updateStatus()
    } catch (error) {
      if (!quiet) void vscode.window.showErrorMessage(`Could not read your sessions: ${messageOf(error)}`)
    }
  }

  sessionChanged(session: Session): void {
    const index = this.sessions.findIndex((known) => known.id === session.id)
    if (index === -1) this.sessions.unshift(session)
    else this.sessions[index] = session
    this.tree.set(this.sessions)
    this.updateStatus()
  }

  open(sessionId: string): void {
    SessionPanel.show(
      {
        extensionUri: this.context.extensionUri,
        api: () => this.api(),
        sessionChanged: (session) => this.sessionChanged(session),
        showDiff: (id, key, diff) => this.showDiff(id, key, diff),
      },
      sessionId,
    )
  }

  async pickSession(): Promise<void> {
    await this.refresh()
    const picked = await vscode.window.showQuickPick(
      this.sessions.map((session) => ({
        label: `${session.project_id} · ${session.agent}`,
        description: STATE_LABELS[session.state],
        detail: session.model ?? undefined,
        sessionId: session.id,
      })),
      { title: "Open an Otari session" },
    )
    if (picked) this.open(picked.sessionId)
  }

  async startSession(): Promise<void> {
    const api = this.api()
    if (!api) return
    let runners: Runner[]
    try {
      runners = await api.runners()
    } catch (error) {
      void vscode.window.showErrorMessage(`Could not read your runners: ${messageOf(error)}`)
      return
    }
    if (runners.length === 0) {
      void vscode.window.showInformationMessage(
        "No runner is connected to this gateway yet. Start one with `otari runner start` or the Otari Runner app.",
      )
      return
    }
    const order = { online: 0, stale: 1, offline: 2 }
    const runner =
      runners.length === 1
        ? runners[0]
        : (
            await vscode.window.showQuickPick(
              [...runners]
                .sort((a, b) => order[a.reachability] - order[b.reachability])
                .map((item) => ({ label: item.label, description: item.reachability, runner: item })),
              { title: "Start a session: runner" },
            )
          )?.runner
    if (!runner) return
    if (runner.projects.length === 0 || runner.agents.length === 0) {
      void vscode.window.showWarningMessage(
        `${runner.label} offers no ${runner.projects.length === 0 ? "projects" : "agents"}. Add one on that machine first.`,
      )
      return
    }

    const folders = new Set(vscode.workspace.workspaceFolders?.map((folder) => folder.name))
    const project = await pick(
      [...runner.projects]
        .sort((a, b) => Number(folders.has(b)) - Number(folders.has(a)))
        .map((id) => ({ label: id, description: folders.has(id) ? "this folder" : undefined, value: id })),
      "Start a session: project",
    )
    if (!project) return
    const agent = await pick(
      runner.agents.map((item) => ({ label: item.label, description: item.agent, value: item })),
      "Start a session: agent",
    )
    if (!agent) return
    const modes: SessionMode[] = agent.capabilities.approvals ? ["approval", "plan", "auto"] : ["auto"]
    const mode = await pick(
      modes.map((value) => ({ label: MODE_LABELS[value], detail: MODE_DESCRIPTIONS[value], value })),
      "Start a session: mode",
    )
    if (!mode) return
    const model = await vscode.window.showInputBox({
      title: "Start a session: model",
      prompt: "The model the agent uses through Otari. Leave it empty for the agent's default.",
      ignoreFocusOut: true,
    })
    if (model === undefined) return

    try {
      const session = await api.createSession({
        runner_id: runner.id,
        project_id: project,
        agent: agent.agent,
        mode,
        ...(model.trim() ? { model: model.trim() } : {}),
      })
      this.sessionChanged(session)
      this.open(session.id)
    } catch (error) {
      void vscode.window.showErrorMessage(`Could not start the session: ${messageOf(error)}`)
    }
  }

  private async showDiff(sessionId: string, key: string, diff: string): Promise<void> {
    const uri = vscode.Uri.from({ scheme: REVIEW_SCHEME, path: `/${sessionId}/${key}.diff` })
    this.reviews.set(uri.toString(), visible(diff))
    this.reviewChanged.fire(uri)
    const document = await vscode.workspace.openTextDocument(uri)
    await vscode.languages.setTextDocumentLanguage(document, "diff")
    await vscode.window.showTextDocument(document, { preview: true, viewColumn: vscode.ViewColumn.Beside })
  }

  private updateStatus(): void {
    const waiting = this.sessions.filter((session) => session.state === "waiting_approval")
    const working = this.sessions.filter((session) => session.state === "running")
    for (const session of waiting) {
      if (this.waitingNotified.has(session.id) || SessionPanel.isVisible(session.id)) continue
      void vscode.window
        .showInformationMessage(`An Otari session on ${session.project_id} is waiting for your approval.`, "Open")
        .then((choice) => {
          if (choice) this.open(session.id)
        })
    }
    this.waitingNotified = new Set(waiting.map((session) => session.id))

    if (waiting.length > 0) {
      this.status.text = `$(bell-dot) Otari: ${waiting.length} waiting`
      this.status.tooltip = "A session is waiting for your approval"
      this.status.command = { title: "Open", command: "otariRemote.openSession", arguments: [waiting[0].id] }
      this.status.show()
    } else if (working.length > 0) {
      this.status.text = `$(sync~spin) Otari: ${working.length} working`
      this.status.tooltip = "Sessions with a turn running"
      this.status.command =
        working.length === 1
          ? { title: "Open", command: "otariRemote.openSession", arguments: [working[0].id] }
          : "otariRemote.openSession"
      this.status.show()
    } else {
      this.status.hide()
    }
  }
}

async function pick<T>(items: (vscode.QuickPickItem & { value: T })[], title: string): Promise<T | undefined> {
  if (items.length === 1) return items[0].value
  return (await vscode.window.showQuickPick(items, { title, ignoreFocusOut: true }))?.value
}

/** The configured gateway as the sessions view names it. */
function gatewayName(): string {
  const url = vscode.workspace.getConfiguration("otariRemote").get<string>("url", "http://localhost:8000")
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

const STATE_ICONS: Record<SessionState, vscode.ThemeIcon> = {
  created: new vscode.ThemeIcon("loading~spin"),
  ready: new vscode.ThemeIcon("circle-filled", new vscode.ThemeColor("testing.iconPassed")),
  running: new vscode.ThemeIcon("sync~spin"),
  waiting_approval: new vscode.ThemeIcon("bell-dot", new vscode.ThemeColor("editorWarning.foreground")),
  unknown: new vscode.ThemeIcon("warning", new vscode.ThemeColor("editorWarning.foreground")),
  failed: new vscode.ThemeIcon("error", new vscode.ThemeColor("errorForeground")),
  closed: new vscode.ThemeIcon("circle-outline"),
}

class SessionTree implements vscode.TreeDataProvider<Session> {
  private sessions: Session[] = []
  private readonly changed = new vscode.EventEmitter<undefined>()
  readonly onDidChangeTreeData = this.changed.event

  set(sessions: Session[]): void {
    this.sessions = [...sessions]
    this.changed.fire(undefined)
  }

  getChildren(element?: Session): Session[] {
    return element ? [] : this.sessions
  }

  getTreeItem(session: Session): vscode.TreeItem {
    const item = new vscode.TreeItem(session.project_id)
    item.id = session.id
    item.description = `${session.agent} · ${STATE_LABELS[session.state]}`
    item.iconPath = STATE_ICONS[session.state]
    const tooltip = new vscode.MarkdownString()
    tooltip.appendText(
      [
        `${session.project_id} · ${session.agent}`,
        `State: ${STATE_LABELS[session.state]}`,
        `Mode: ${MODE_LABELS[session.mode]}`,
        `Model: ${session.model ?? "default"}`,
        `Runner: ${session.runner_reachability}`,
        `Updated: ${new Date(session.updated_at).toLocaleString()}`,
      ].join("\n"),
    )
    item.tooltip = tooltip
    item.command = { title: "Open Session", command: "otariRemote.openSession", arguments: [session.id] }
    return item
  }
}
