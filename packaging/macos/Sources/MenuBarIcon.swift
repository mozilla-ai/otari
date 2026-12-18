import AppKit

/// The Otari mark as a template image, so the menu bar tints it for light and dark mode.
/// Running: the whole mark. Stopped: dimmed. Something missing: dimmed, with a dot.
enum MenuBarIcon {
    private static let size = NSSize(width: 19, height: 17.4)

    private static let mark: NSImage? = {
        guard let url = Bundle.main.url(forResource: "MenuBarIcon", withExtension: "svg") else { return nil }
        return NSImage(contentsOf: url)
    }()

    static func image(for status: RunnerStatus?) -> NSImage {
        let running = status?.service.running == true
        let attention = status.map { !$0.service.running && !$0.missing.isEmpty } ?? false
        let image = NSImage(size: size, flipped: false) { rect in
            if let mark {
                mark.draw(in: rect, from: .zero, operation: .sourceOver, fraction: running ? 1 : 0.4)
            } else {
                NSBezierPath(ovalIn: rect.insetBy(dx: 3, dy: 3)).fill()
            }
            if attention {
                let dot = NSRect(x: rect.maxX - 6, y: rect.minY, width: 6, height: 6)
                NSColor.black.setFill()
                NSBezierPath(ovalIn: dot).fill()
            }
            return true
        }
        image.isTemplate = true
        return image
    }
}
