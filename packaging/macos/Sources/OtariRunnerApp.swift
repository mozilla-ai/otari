import AppKit
import SwiftUI

@main
struct OtariRunnerApp: App {
    @StateObject private var model = RunnerModel()

    var body: some Scene {
        MenuBarExtra {
            RunnerMenu(model: model)
        } label: {
            Image(nsImage: MenuBarIcon.image(for: model.status))
                .accessibilityLabel("Otari Runner")
        }
        .menuBarExtraStyle(.window)
    }
}
