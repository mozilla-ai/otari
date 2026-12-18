import AppKit

/// The Otari mark with a relay badge, as a template image so the menu bar tints it for light and
/// dark mode. Running: the whole icon. Stopped: dimmed. Something missing: dimmed, with `!` in the badge.
enum MenuBarIcon {
    private static let size = NSSize(width: 19, height: 17.4)

    private static let mark: NSImage? = {
        guard let url = Bundle.main.url(forResource: "MenuBarIcon", withExtension: "svg") else { return nil }
        return NSImage(contentsOf: url)
    }()

    static func image(for status: RunnerStatus?) -> NSImage {
        let running = status?.service.running == true
        let attention = status.map { !$0.service.running && !$0.missing.isEmpty } ?? false
        let fraction: CGFloat = running ? 1 : 0.4
        let image = NSImage(size: size, flipped: false) { rect in
            if let mark {
                mark.draw(in: rect, from: .zero, operation: .sourceOver, fraction: fraction)
            } else {
                NSBezierPath(ovalIn: rect.insetBy(dx: 3, dy: 3)).fill()
            }
            let badge = NSRect(x: rect.maxX - 10, y: rect.minY - 0.5, width: 10, height: 10)
            NSGraphicsContext.current?.compositingOperation = .clear
            NSBezierPath(ovalIn: badge.insetBy(dx: -1.3, dy: -1.3)).fill()
            NSGraphicsContext.current?.compositingOperation = .sourceOver
            NSColor.black.withAlphaComponent(attention ? 1 : fraction).setFill()
            NSBezierPath(ovalIn: badge).fill()
            if let glyph = symbol(attention ? "exclamationmark" : "arrow.left.arrow.right") {
                let glyphSize = glyph.size
                let frame = NSRect(
                    x: badge.midX - glyphSize.width / 2, y: badge.midY - glyphSize.height / 2,
                    width: glyphSize.width, height: glyphSize.height)
                glyph.draw(in: frame, from: .zero, operation: .destinationOut, fraction: 1)
            }
            return true
        }
        image.isTemplate = true
        return image
    }

    private static func symbol(_ name: String) -> NSImage? {
        let config = NSImage.SymbolConfiguration(pointSize: 6.2, weight: .bold)
            .applying(.init(paletteColors: [.black]))
        return NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(config)
    }
}
