import SwiftUI

// What the instrument panels under a stage share.

/// One curve of a line chart.
struct ChartLine {
    let values: [Double]
    let color: Color
    var width: CGFloat = 1.7
    var opacity = 0.95
    /// Dash lengths, or empty for a solid line.
    var dash: [CGFloat] = []
}

extension GraphicsContext {
    /// Curves against sample index on one vertical scale that includes zero,
    /// with the scale's ends and zero labelled on the left.
    /// `minimumSpan` keeps a nearly constant series from filling the chart with its noise.
    func draw(lines: [ChartLine], size: CGSize, minimumSpan: Double = 1, labelFormat: String = "%+.0f") {
        let count = lines.map(\.values.count).max() ?? 0
        guard count > 0 else { return }
        let left: CGFloat = 46, right: CGFloat = 10, top: CGFloat = 10, bottom: CGFloat = 14
        let width = max(size.width - left - right, 10)
        let height = max(size.height - top - bottom, 10)

        var low = 0.0, high = 0.0
        for line in lines {
            for value in line.values {
                low = min(low, value)
                high = max(high, value)
            }
        }
        let span = max(high - low, minimumSpan)
        low -= 0.1 * span
        high += 0.1 * span

        func y(_ value: Double) -> CGFloat { top + CGFloat(1 - (value - low) / (high - low)) * height }
        func x(_ index: Int) -> CGFloat { left + CGFloat(index) / CGFloat(max(count - 1, 1)) * width }

        var zero = Path()
        zero.move(to: CGPoint(x: left, y: y(0)))
        zero.addLine(to: CGPoint(x: size.width - right, y: y(0)))
        stroke(zero, with: .color(Theme.hairline), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))

        // The ends of the scale, and zero where it is clear of both.
        var labels = [(String(format: labelFormat, high), top + 4), (String(format: labelFormat, low), size.height - bottom - 4)]
        if labels.allSatisfy({ abs($0.1 - y(0)) > 11 }) { labels.append(("0", y(0))) }
        for (label, position) in labels {
            draw(Text(label).font(.system(size: 8.5, design: .monospaced)).foregroundStyle(Theme.inkMuted),
                 at: CGPoint(x: left - 5, y: position), anchor: .trailing)
        }

        for line in lines {
            var path = Path()
            for (index, value) in line.values.enumerated() {
                let point = CGPoint(x: x(index), y: y(value))
                if index == 0 { path.move(to: point) } else { path.addLine(to: point) }
            }
            stroke(path, with: .color(line.color.opacity(line.opacity)), style: StrokeStyle(lineWidth: line.width, lineCap: line.dash.isEmpty ? .round : .butt, lineJoin: .round, dash: line.dash))
        }
    }
}

/// A colour swatch, a symbol and optionally its current value.
struct ChartLegend: View {
    let latex: String
    var value: String?
    let color: Color

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 3).alignmentGuide(.firstTextBaseline) { $0[.bottom] + 3 }
            MathText(latex, size: value == nil ? 11 : 11.5, color: Theme.inkSecondary)
            if let value {
                Text(value).font(.system(size: 10.5, weight: .semibold, design: .monospaced)).monospacedDigit().foregroundStyle(color)
            }
        }
    }
}

extension View {
    /// The recessed background a chart is drawn on.
    func chartWell() -> some View {
        background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline, lineWidth: 1))
    }
}

/// The title line of an instrument panel, with a badge on the right.
struct ChartHeader<Trailing: View>: View {
    let title: String
    @ViewBuilder let trailing: Trailing

    var body: some View {
        HStack(spacing: 8) {
            Text(title).font(.system(size: 10, weight: .bold, design: .monospaced)).foregroundStyle(Theme.inkSecondary)
            Spacer()
            trailing
        }
    }
}
