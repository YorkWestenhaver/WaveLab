import AppKit
import SwiftMath
import SwiftUI

/// LaTeX typeset with an OpenType math font and cached by content.
@MainActor
enum MathTypesetter {
    struct Rendered {
        let image: NSImage
        /// Distance from the baseline to the bottom edge of the image.
        let descent: CGFloat
    }

    private struct Key: Hashable {
        let latex: String
        let size: CGFloat
        let color: UInt32
    }

    private static var cache: [Key: Rendered?] = [:]

    static func render(_ latex: String, size: CGFloat, color: NSColor) -> Rendered? {
        let rgb = color.usingColorSpace(.sRGB) ?? color
        let packed = UInt32(rgb.redComponent * 255) << 24 | UInt32(rgb.greenComponent * 255) << 16
            | UInt32(rgb.blueComponent * 255) << 8 | UInt32(rgb.alphaComponent * 255)
        let key = Key(latex: latex, size: size, color: packed)
        if let cached = cache[key] { return cached }

        var source = MathImage(latex: latex, fontSize: size, textColor: color, labelMode: .text, textAlignment: .left)
        let (error, image, layout) = source.asImage()
        let rendered: Rendered? = (error == nil && image != nil && layout != nil)
            ? Rendered(image: image!, descent: layout!.descent)
            : nil
        cache[key] = rendered
        return rendered
    }
}

/// One formula, aligned to the text baseline of its neighbours.
struct MathText: View {
    let latex: String
    var size: CGFloat = 14
    var color: Color = .white

    init(_ latex: String, size: CGFloat = 14, color: Color = .white) {
        self.latex = latex
        self.size = size
        self.color = color
    }

    var body: some View {
        if let rendered = MathTypesetter.render(latex, size: size, color: NSColor(color)) {
            Image(nsImage: rendered.image)
                .alignmentGuide(.firstTextBaseline) { $0[.bottom] - rendered.descent }
                .alignmentGuide(.lastTextBaseline) { $0[.bottom] - rendered.descent }
                .accessibilityLabel(latex)
        } else {
            Text(latex).font(.system(size: size * 0.8, design: .monospaced)).foregroundStyle(color)
        }
    }
}

/// Prose with inline formulas between dollar signs. It is one `Text`, so it
/// wraps and truncates like any other.
struct MathProse: View {
    let text: String
    var size: CGFloat = 12
    var color: Color = .white
    var weight: Font.Weight = .regular

    init(_ text: String, size: CGFloat = 12, color: Color = .white, weight: Font.Weight = .regular) {
        self.text = text
        self.size = size
        self.color = color
        self.weight = weight
    }

    var body: some View {
        composed.font(.system(size: size, weight: weight)).foregroundStyle(color)
    }

    private var composed: Text {
        var result = Text("")
        for (index, part) in text.components(separatedBy: "$").enumerated() where !part.isEmpty {
            if index % 2 == 0 {
                result = result + Text(part)
            } else if let rendered = MathTypesetter.render(part, size: size * 1.08, color: NSColor(color)) {
                result = result + Text(Image(nsImage: rendered.image)).baselineOffset(-rendered.descent)
            } else {
                result = result + Text(part).font(.system(size: size, design: .monospaced))
            }
        }
        return result
    }
}

extension GraphicsContext {
    /// Draws a formula in a `Canvas`.
    @MainActor
    func draw(math latex: String, size: CGFloat, color: Color, at point: CGPoint, anchor: UnitPoint = .center) {
        guard let rendered = MathTypesetter.render(latex, size: size, color: NSColor(color)) else { return }
        draw(Image(nsImage: rendered.image), at: point, anchor: anchor)
    }
}
