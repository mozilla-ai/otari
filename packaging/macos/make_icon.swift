// Draws the app icon on macOS's icon grid: the square Otari icon clipped to a rounded square of
// 824 points on a 1024-point canvas, with a relay badge that sets it apart from Otari's own app,
// then written at every size an .iconset holds.
import AppKit

let arguments = CommandLine.arguments
guard arguments.count == 3, let source = NSImage(contentsOfFile: arguments[1]) else {
    FileHandle.standardError.write(Data("usage: make_icon <square icon.png> <out.iconset>\n".utf8))
    exit(2)
}
let iconset = URL(fileURLWithPath: arguments[2])
try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)

func render(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8, samplesPerPixel: 4,
        hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let scale = CGFloat(pixels) / 1024
    let tile = NSRect(x: 100 * scale, y: 100 * scale, width: 824 * scale, height: 824 * scale)
    let shape = NSBezierPath(roundedRect: tile, xRadius: 185 * scale, yRadius: 185 * scale)
    let shadow = NSShadow()
    shadow.shadowColor = NSColor.black.withAlphaComponent(0.25)
    shadow.shadowOffset = NSSize(width: 0, height: -8 * scale)
    shadow.shadowBlurRadius = 18 * scale
    NSGraphicsContext.saveGraphicsState()
    shadow.set()
    NSColor.white.setFill()
    shape.fill()
    NSGraphicsContext.restoreGraphicsState()
    NSGraphicsContext.saveGraphicsState()
    shape.addClip()
    source.draw(in: tile, from: .zero, operation: .sourceOver, fraction: 1)
    NSGraphicsContext.restoreGraphicsState()
    drawBadge(on: tile, scale: scale)
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

func drawBadge(on tile: NSRect, scale: CGFloat) {
    let diameter = 330 * scale
    let badge = NSRect(x: tile.maxX - diameter + 30 * scale, y: tile.minY - 30 * scale, width: diameter, height: diameter)
    NSColor.white.setFill()
    NSBezierPath(ovalIn: badge.insetBy(dx: -14 * scale, dy: -14 * scale)).fill()
    NSColor(red: 0.11, green: 0.12, blue: 0.16, alpha: 1).setFill()
    NSBezierPath(ovalIn: badge).fill()
    let config = NSImage.SymbolConfiguration(pointSize: 150 * scale, weight: .bold)
        .applying(.init(paletteColors: [.white]))
    guard let glyph = NSImage(systemSymbolName: "arrow.left.arrow.right", accessibilityDescription: nil)?
        .withSymbolConfiguration(config) else { return }
    let size = glyph.size
    glyph.draw(in: NSRect(x: badge.midX - size.width / 2, y: badge.midY - size.height / 2, width: size.width, height: size.height))
}

for points in [16, 32, 128, 256, 512] {
    for factor in [1, 2] {
        let name = factor == 1 ? "icon_\(points)x\(points).png" : "icon_\(points)x\(points)@2x.png"
        try render(points * factor).write(to: iconset.appendingPathComponent(name))
    }
}
