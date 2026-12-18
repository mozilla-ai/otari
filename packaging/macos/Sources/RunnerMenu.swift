import SwiftUI

struct RunnerMenu: View {
    @ObservedObject var model: RunnerModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            if let busy = model.busy {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(busy).font(.callout).foregroundStyle(.secondary)
                }
            }
            if let error = model.error {
                Text(error)
                    .font(.callout)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if model.needsRestart {
                HStack {
                    Text("Restart the runner to apply the changes. Its running sessions end.")
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Restart") { Task { await model.restart() } }
                }
            }
            if let status = model.status {
                Divider()
                ProjectsSection(model: model, status: status)
                Divider()
                AgentsSection(model: model, status: status)
            }
            Divider()
            // A DisclosureGroup's toggle does not take clicks in a MenuBarExtra window.
            Button {
                model.showSettings.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: model.showSettings ? "chevron.down" : "chevron.right")
                        .font(.caption.bold())
                        .frame(width: 10)
                    Text("Settings")
                    Spacer()
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            if model.showSettings {
                SettingsForm(model: model)
            }
            Divider()
            footer
        }
        .padding(14)
        .frame(width: 360)
        .disabled(model.busy != nil)
        .task { await model.refresh() }
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 10) {
            Image(nsImage: MenuBarIcon.image(for: model.status))
                .resizable()
                .frame(width: 24, height: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text("Otari Runner").font(.headline)
                Text(summary).font(.caption).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer()
            if let status = model.status, status.service.supported {
                if status.service.running {
                    Button("Stop") { Task { await model.stop() } }
                } else {
                    Button("Start") { Task { await model.start() } }
                        .keyboardShortcut(.defaultAction)
                        .disabled(!status.missing.isEmpty)
                }
            }
        }
    }

    private var summary: String {
        guard let status = model.status else { return "Reading the runner's state…" }
        if status.service.running {
            return "Running for \(status.url)"
        }
        if !status.missing.isEmpty {
            return "Stopped. Needs \(status.missing.joined(separator: ", "))."
        }
        return "Stopped. Ready for \(status.url)"
    }

    private var footer: some View {
        HStack {
            Button("Open Remote") { model.openRemote() }
            Button("Show log") { model.openLog() }
            Spacer()
            Button("Quit") { NSApp.terminate(nil) }
        }
        .buttonStyle(.link)
    }
}

private struct ProjectsSection: View {
    @ObservedObject var model: RunnerModel
    let status: RunnerStatus

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Projects").font(.subheadline.bold())
            if let problem = status.projectsError {
                Text(problem).font(.caption).foregroundStyle(.red)
            }
            ForEach(status.projects) { project in
                HStack {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(project.id)
                        Text(project.path)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    Spacer()
                    Button {
                        Task { await model.removeProject(project.id) }
                    } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.borderless)
                    .help("Stop offering \(project.id)")
                }
            }
            Button("Add project…") { Task { await model.addProject() } }
        }
    }
}

private struct AgentsSection: View {
    @ObservedObject var model: RunnerModel
    let status: RunnerStatus

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Agents").font(.subheadline.bold())
            ForEach(status.agents) { agent in
                HStack(alignment: .firstTextBaseline) {
                    Toggle(isOn: Binding(
                        get: { status.agentsOffered.contains(agent.name) },
                        set: { on in Task { await model.setOffered(agent, on) } }
                    )) {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(agent.label)
                            Text(state(of: agent))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .toggleStyle(.checkbox)
                    Spacer()
                    if !agent.installed {
                        Button("Install") { Task { await model.install(agent) } }
                            .disabled(!agent.canInstall)
                            .help(agent.canInstall ? agent.install.joined(separator: " ") : "Needs \(agent.install.first ?? "npm"): see \(agent.homepage)")
                    } else if !agent.onOtari {
                        Button("Connect") { Task { await model.connect(agent) } }
                            .help("Run otari setup --tool \(agent.name), approving a key in your browser")
                    }
                }
            }
        }
    }

    private func state(of agent: RunnerStatus.Agent) -> String {
        if !agent.installed { return "Not found. Install it, or add its folder under Settings, Extra PATH." }
        if agent.onOtari { return "Ready, on Otari" }
        if agent.offered { return "Ready, on its own providers" }
        return agent.problem ?? "Not ready"
    }
}

private struct SettingsForm: View {
    @ObservedObject var model: RunnerModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Grid(alignment: .leading, horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow {
                    Text("Gateway").gridColumnAlignment(.trailing)
                    TextField("https://otari.example.com", text: $model.draftURL)
                }
                GridRow {
                    Text("Name")
                    TextField("This Mac", text: $model.draftLabel)
                }
                GridRow {
                    Text("Runner key")
                    SecureField(
                        model.status?.keyStored == true ? "Stored in your Keychain" : "A remote:run key",
                        text: $model.draftKey
                    )
                }
            }
            Toggle("Allow plain HTTP to another machine", isOn: $model.draftAllowHTTP)
                .font(.callout)
            HStack {
                Spacer()
                Button("Save") { Task { await model.saveSettings() } }
            }
            Text("Advanced").font(.caption.bold()).padding(.top, 4)
            Grid(alignment: .leading, horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow {
                    Text("Otari folder").gridColumnAlignment(.trailing)
                    TextField("Your home folder", text: $model.setupHome)
                }
                GridRow {
                    Text("Extra PATH")
                    TextField("/path/to/bin", text: $model.extraPath)
                }
            }
            Text("Changes to the advanced fields apply to the next action, and to the runner once it starts again.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .textFieldStyle(.roundedBorder)
        .padding(.top, 6)
    }
}
