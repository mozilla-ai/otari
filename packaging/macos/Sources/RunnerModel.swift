import AppKit
import Foundation

/// What `otari runner status --json` reports. The CLI owns every rule; the app only shows it.
struct RunnerStatus: Decodable {
    struct Project: Decodable, Identifiable {
        let id: String
        let path: String
    }

    struct Agent: Decodable, Identifiable {
        let name: String
        let label: String
        let installed: Bool
        let onOtari: Bool
        let offered: Bool
        let problem: String?
        let install: [String]
        let canInstall: Bool
        let homepage: String
        var id: String { name }
    }

    struct Service: Decodable {
        let supported: Bool
        let installed: Bool
        let running: Bool
        let pid: Int?
        let logPath: String
    }

    let url: String
    let label: String
    let agentsOffered: [String]
    let allowHttp: Bool
    let keyStored: Bool
    let projects: [Project]
    let projectsError: String?
    let agents: [Agent]
    let service: Service

    /// What keeps `otari runner service start` from starting, in the CLI's own checks' order.
    var missing: [String] {
        var missing: [String] = []
        if !keyStored { missing.append("a runner key") }
        if projectsError != nil || projects.isEmpty { missing.append("a project") }
        let offered = agents.filter { agentsOffered.contains($0.name) }
        if offered.contains(where: { !$0.offered }) { missing.append("a ready agent") }
        return missing
    }
}

@MainActor
final class RunnerModel: ObservableObject {
    @Published private(set) var status: RunnerStatus?
    @Published private(set) var busy: String?
    @Published var error: String?
    @Published var needsRestart = false
    @Published var showSettings = false

    @Published var draftURL = ""
    @Published var draftLabel = ""
    @Published var draftAllowHTTP = false
    @Published var draftKey = ""

    /// Where `otari setup` keeps its state, when it is not the home folder (as in a demo setup).
    @Published var setupHome: String = UserDefaults.standard.string(forKey: "setupHome") ?? "" {
        didSet { UserDefaults.standard.set(setupHome, forKey: "setupHome") }
    }
    /// Folders searched before the login shell's PATH, for agents installed outside it.
    @Published var extraPath: String = UserDefaults.standard.string(forKey: "extraPath") ?? "" {
        didSet { UserDefaults.standard.set(extraPath, forKey: "extraPath") }
    }

    private var loginPath = LoginShell.fallback
    private var draftsLoaded = false
    private var timer: Timer?

    init() {
        Task {
            loginPath = await LoginShell.path()
            await refresh()
        }
        timer = Timer.scheduledTimer(withTimeInterval: 15, repeats: true) { [weak self] _ in
            Task { await self?.refresh() }
        }
    }

    var searchPath: String {
        let extra = extraPath.trimmingCharacters(in: .whitespaces)
        return extra.isEmpty ? loginPath : "\(extra):\(loginPath)"
    }

    private var environment: [String: String] {
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = searchPath
        let home = (setupHome as NSString).expandingTildeInPath.trimmingCharacters(in: .whitespaces)
        if home.isEmpty {
            environment.removeValue(forKey: "OTARI_SETUP_HOME")
        } else {
            environment["OTARI_SETUP_HOME"] = home
            environment["PI_CODING_AGENT_DIR"] = (home as NSString).appendingPathComponent(".pi/agent")
        }
        return environment
    }

    func refresh() async {
        let result = await CLI.run(["runner", "status", "--json"], environment: environment)
        guard result.ok else {
            error = result.message
            return
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            let decoded = try decoder.decode(RunnerStatus.self, from: Data(result.stdout.utf8))
            status = decoded
            if !draftsLoaded {
                draftURL = decoded.url
                draftLabel = decoded.label
                draftAllowHTTP = decoded.allowHttp
                draftsLoaded = true
            }
        } catch {
            self.error = "Could not read the runner's status: \(error.localizedDescription)"
        }
    }

    private func perform(_ what: String, _ arguments: [String], input: String? = nil, changesRunner: Bool = false) async {
        busy = what
        error = nil
        let result = await CLI.run(arguments, input: input, environment: environment)
        busy = nil
        if !result.ok {
            error = result.message
        } else if changesRunner && status?.service.running == true {
            needsRestart = true
        }
        await refresh()
    }

    func start() async {
        await perform("Starting the runner…", ["runner", "service", "start", "--path", searchPath])
        needsRestart = false
    }

    func stop() async {
        await perform("Stopping the runner…", ["runner", "service", "stop"])
        needsRestart = false
    }

    func restart() async {
        await stop()
        await start()
    }

    func addProject() async {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Add project"
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        await perform("Adding the project…", ["runner", "projects", "add", Self.projectID(for: folder), folder.path], changesRunner: true)
    }

    func removeProject(_ id: String) async {
        await perform("Removing the project…", ["runner", "projects", "remove", id], changesRunner: true)
    }

    func install(_ agent: RunnerStatus.Agent) async {
        await perform("Installing \(agent.label)…", ["runner", "agents", "install", agent.name])
    }

    /// `otari setup` opens the browser to approve a key for this machine and waits for the approval.
    func connect(_ agent: RunnerStatus.Agent) async {
        guard let url = status?.url else { return }
        await perform("Approve \(agent.label) in your browser…", ["setup", "--tool", agent.name, "--url", url, "--json"], changesRunner: true)
    }

    func setOffered(_ agent: RunnerStatus.Agent, _ on: Bool) async {
        var names = status?.agentsOffered ?? []
        names.removeAll { $0 == agent.name }
        if on { names.append(agent.name) }
        guard !names.isEmpty else {
            error = "The runner offers at least one agent."
            return
        }
        await perform("Saving…", ["runner", "configure"] + names.flatMap { ["--agent", $0] }, changesRunner: true)
    }

    func saveSettings() async {
        var arguments = ["runner", "configure", "--url", draftURL.trimmingCharacters(in: .whitespaces)]
        let label = draftLabel.trimmingCharacters(in: .whitespaces)
        if !label.isEmpty { arguments += ["--label", label] }
        arguments.append(draftAllowHTTP ? "--allow-http" : "--no-allow-http")
        let key = draftKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty { arguments.append("--key-stdin") }
        await perform("Saving…", arguments, input: key.isEmpty ? nil : key, changesRunner: true)
        if error == nil { draftKey = "" }
    }

    func openRemote() {
        guard let base = status?.url, let url = URL(string: base + "/remote") else { return }
        NSWorkspace.shared.open(url)
    }

    func openLog() {
        guard let path = status?.service.logPath else { return }
        if FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.open(URL(fileURLWithPath: path))
        } else {
            error = "The runner has not written a log yet."
        }
    }

    /// A project id is letters, digits, "_" or "-", up to 64 characters; the folder's name, made to fit.
    static func projectID(for folder: URL) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_-"))
        let mapped = folder.lastPathComponent.lowercased().unicodeScalars.map {
            $0.isASCII && allowed.contains($0) ? Character($0) : "-"
        }
        let id = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return String((id.isEmpty ? "project" : id).prefix(64))
    }
}
