import SwiftUI
import WaveLabCore

/// The two instrument panels under the stage, for the focused session:
/// energy against time, and the dispersion relation with the live spectrum.
struct DiagnosticsCharts: View {
    let app: AppModel

    var body: some View {
        HStack(spacing: 10) {
            EnergyPanel(app: app, session: app.focused)
            SpectrumPanel(app: app, session: app.focused)
        }
    }
}

// MARK: - Energy

private struct EnergyPanel: View {
    @Environment(\.colorScheme) private var colorScheme
    let app: AppModel
    let session: SimulationSession

    var body: some View {
        let d = session.diagnostics
        let conservative = session.model.isConservative(session.parameters)
        let highlight = app.highlight
        let _ = colorScheme

        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("ENERGY").font(.system(size: 10, weight: .bold, design: .monospaced)).foregroundStyle(Theme.inkSecondary)
                Spacer()
                if conservative {
                    Badge(text: String(format: "H conserved · drift %.1e", d.relativeHamiltonianDrift), icon: "checkmark.seal.fill", color: Theme.total)
                } else {
                    Badge(text: "H(t) changes: the box is expanding", icon: "arrow.up.left.and.arrow.down.right", color: Theme.expansion)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 12) {
                legend(#"E_{\mathrm{kin}}"#, value: String(format: "%+.2f", d.kineticEnergy), color: Theme.kinetic)
                legend(#"E_{\mathrm{pot}}"#, value: String(format: "%+.2f", d.potentialEnergy), color: Theme.potential)
                legend("H", value: String(format: "%+.3f", d.hamiltonian), color: Theme.total)
                Spacer()
                legend("M", value: String(format: "%.2f", d.mass), color: Theme.inkMuted)
            }

            Canvas { context, size in
                draw(context, size: size, history: session.history, highlight: highlight)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline, lineWidth: 1))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .panel(highlighted: [.totalHamiltonian, .dispersionKinetic, .nonlinearityPotential, .gravityPotential].contains(highlight) ? Theme.total : nil)
    }

    private func legend(_ latex: String, value: String, color: Color) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 3).alignmentGuide(.firstTextBaseline) { $0[.bottom] + 3 }
            MathText(latex, size: 11.5, color: Theme.inkSecondary)
            Text(value).font(.system(size: 10.5, weight: .semibold, design: .monospaced)).monospacedDigit().foregroundStyle(color)
        }
    }

    private func draw(_ context: GraphicsContext, size: CGSize, history: [EnergySample], highlight: HighlightTarget) {
        guard !history.isEmpty else { return }
        let left: CGFloat = 46, right: CGFloat = 10, top: CGFloat = 10, bottom: CGFloat = 14
        let width = max(size.width - left - right, 10)
        let height = max(size.height - top - bottom, 10)

        var low = 0.0, high = 0.0
        for sample in history {
            low = min(low, sample.kinetic, sample.potential, sample.total)
            high = max(high, sample.kinetic, sample.potential, sample.total)
        }
        let span = max(high - low, 1.0)
        low -= 0.1 * span
        high += 0.1 * span

        func y(_ value: Double) -> CGFloat { top + CGFloat(1 - (value - low) / (high - low)) * height }
        func x(_ index: Int) -> CGFloat { left + CGFloat(index) / CGFloat(max(history.count - 1, 1)) * width }

        var zero = Path()
        zero.move(to: CGPoint(x: left, y: y(0)))
        zero.addLine(to: CGPoint(x: size.width - right, y: y(0)))
        context.stroke(zero, with: .color(Theme.hairline), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))

        for (label, position) in [(String(format: "%+.0f", high), top + 4), ("0", y(0)), (String(format: "%+.0f", low), size.height - bottom - 4)] {
            context.draw(Text(label).font(.system(size: 8.5, design: .monospaced)).foregroundStyle(Theme.inkMuted),
                         at: CGPoint(x: left - 5, y: position), anchor: .trailing)
        }

        func stroke(_ value: (EnergySample) -> Double, color: Color, width: CGFloat, opacity: Double = 0.95) {
            var path = Path()
            for (index, sample) in history.enumerated() {
                let point = CGPoint(x: x(index), y: y(value(sample)))
                if index == 0 { path.move(to: point) } else { path.addLine(to: point) }
            }
            context.stroke(path, with: .color(color.opacity(opacity)), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
        }
        let gravity = highlight == .nonlinearityPotential || highlight == .gravityPotential
        stroke({ $0.kinetic }, color: Theme.kinetic, width: highlight == .dispersionKinetic ? 2.6 : 1.7)
        stroke({ $0.potential }, color: Theme.potential, width: gravity ? 2.6 : 1.7)
        stroke({ $0.total }, color: Theme.total, width: (highlight == .totalHamiltonian ? 3.2 : 2.3) + 3, opacity: 0.18)
        stroke({ $0.total }, color: Theme.total, width: highlight == .totalHamiltonian ? 3.2 : 2.3)
    }
}

// MARK: - Dispersion and spectrum

private struct SpectrumPanel: View {
    @Environment(\.colorScheme) private var colorScheme
    let app: AppModel
    let session: SimulationSession

    var body: some View {
        let d = session.diagnostics
        let model = session.model
        let kc = model.criticalWavenumber(session.parameters, dimension: session.dimension, time: d.time)
        let _ = colorScheme

        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("DISPERSION AND LIVE SPECTRUM").font(.system(size: 10, weight: .bold, design: .monospaced)).foregroundStyle(Theme.inkSecondary)
                Spacer()
                if kc > 0.02 {
                    Badge(text: String(format: "unstable for 0 < k < %.2f", kc), icon: "flame.fill", color: Theme.unstable)
                } else {
                    Badge(text: "every k is stable", icon: "checkmark.shield.fill", color: Theme.cyan)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 12) {
                key(#"\gamma(k)=\mathrm{Im}\,\omega"#, color: Theme.unstable)
                key(#"|\hat\psi(k)|"#, color: Theme.cyan)
                Spacer()
                if session.isExpanding {
                    HStack(spacing: 4) {
                        Text("comoving").font(.system(size: 9.5, design: .monospaced))
                        MathText("k", size: 10.5, color: Theme.inkMuted)
                        Text(String(format: "at a = %.2f", d.scaleFactor)).font(.system(size: 9.5, design: .monospaced)).monospacedDigit()
                    }
                    .foregroundStyle(Theme.inkMuted)
                }
            }

            HStack(spacing: 8) {
                Canvas { context, size in
                    drawSpectrum(context, size: size, d: d, kc: kc)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline, lineWidth: 1))

                Canvas { context, size in
                    drawFrequencyPlane(context, size: size, time: d.time)
                }
                .frame(width: 122)
                .frame(maxHeight: .infinity)
                .background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline, lineWidth: 1))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .panel(highlighted: app.highlight == .dispersionSpectrum ? Theme.unstable : nil)
    }

    private func key(_ latex: String, color: Color) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 3).alignmentGuide(.firstTextBaseline) { $0[.bottom] + 3 }
            MathText(latex, size: 11, color: Theme.inkSecondary)
        }
    }

    private func point(_ k: Double, time: Double) -> DispersionPoint {
        session.model.dispersion(k: k, session.parameters, dimension: session.dimension, time: time)
    }

    /// Growth rate against k, with the measured spectrum as bars behind it.
    private func drawSpectrum(_ context: GraphicsContext, size: CGSize, d: DiagnosticsSnapshot, kc: Double) {
        let left: CGFloat = 26, right: CGFloat = 10, top: CGFloat = 10, bottom: CGFloat = 16
        let width = max(size.width - left - right, 10)
        let height = max(size.height - top - bottom, 10)
        let kMax = max(d.spectrumMaxK, 1)
        let floor = top + height

        func x(_ k: Double) -> CGFloat { left + CGFloat(min(k / kMax, 1)) * width }

        let samples = 96
        let curve = (0...samples).map { point(kMax * Double($0) / Double(samples), time: d.time) }
        let yMax = max(1.25 * (curve.map(\.growthRate).max() ?? 0), 2.2)
        func y(_ value: Double) -> CGFloat { top + CGFloat(1 - min(max(value / yMax, 0), 1)) * height }

        if kc > 0.01 {
            let edge = x(kc)
            context.fill(Path(CGRect(x: left, y: top, width: max(0, edge - left), height: height)), with: .color(Theme.unstable.opacity(0.10)))
            var line = Path()
            line.move(to: CGPoint(x: edge, y: top))
            line.addLine(to: CGPoint(x: edge, y: floor))
            context.stroke(line, with: .color(Theme.unstable.opacity(0.45)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
            context.draw(math: "k_c", size: 10, color: Theme.unstable, at: CGPoint(x: min(edge + 4, size.width - 18), y: top + 8), anchor: .leading)
        }

        var base = Path()
        base.move(to: CGPoint(x: left, y: floor))
        base.addLine(to: CGPoint(x: size.width - right, y: floor))
        context.stroke(base, with: .color(Theme.hairline), lineWidth: 1)

        // Square-root compressed so growing sidebands show early.
        let reference = max(d.referenceAmplitude, 0.25)
        let barWidth = max(2.2, width / CGFloat(max(d.spectrum.count, 1)) * 0.7)
        for (bin, magnitude) in d.spectrum.enumerated() where magnitude > 0 {
            let k = d.spectrumK(bin: bin)
            let barHeight = CGFloat(min(1, (Double(magnitude) / (reference * 1.15)).squareRoot())) * height * 0.92
            guard barHeight > 0.5 else { continue }
            // The first shell holds the uniform background, which is not a growing mode.
            let color = (bin > 0 && k < kc) ? Theme.orange.opacity(0.85) : Theme.cyan.opacity(0.68)
            context.fill(Path(roundedRect: CGRect(x: x(k) - barWidth / 2, y: floor - barHeight, width: barWidth, height: barHeight), cornerRadius: 1.5), with: .color(color))
        }

        var fill = Path()
        var line = Path()
        fill.move(to: CGPoint(x: left, y: floor))
        for (index, sample) in curve.enumerated() {
            let p = CGPoint(x: x(sample.k), y: y(sample.growthRate))
            fill.addLine(to: p)
            if index == 0 { line.move(to: p) } else { line.addLine(to: p) }
        }
        fill.addLine(to: CGPoint(x: x(kMax), y: floor))
        fill.closeSubpath()
        context.fill(fill, with: .color(Theme.unstable.opacity(0.18)))
        context.stroke(line, with: .color(Theme.unstable), style: StrokeStyle(lineWidth: 2, lineJoin: .round))

        for tick in stride(from: 0.0, through: kMax, by: 1.0) {
            context.draw(Text(String(format: "%.0f", tick)).font(.system(size: 8.5, design: .monospaced)).foregroundStyle(Theme.inkMuted),
                         at: CGPoint(x: x(tick), y: size.height - 6), anchor: .center)
        }
        context.draw(math: "k", size: 10, color: Theme.inkMuted, at: CGPoint(x: size.width - 6, y: size.height - 7), anchor: .trailing)
    }

    /// Frequencies ±ω(k) in the complex plane. Stable modes sit on the real
    /// axis; unstable ones have left it for the imaginary axis.
    private func drawFrequencyPlane(_ context: GraphicsContext, size: CGSize, time: Double) {
        let centre = CGPoint(x: size.width * 0.5, y: size.height * 0.52)
        let radius = min(size.width, size.height) * 0.36
        let scale = 3.2

        var axes = Path()
        axes.move(to: CGPoint(x: 8, y: centre.y))
        axes.addLine(to: CGPoint(x: size.width - 8, y: centre.y))
        axes.move(to: CGPoint(x: centre.x, y: 16))
        axes.addLine(to: CGPoint(x: centre.x, y: size.height - 10))
        context.stroke(axes, with: .color(Theme.hairline), lineWidth: 1)
        context.draw(math: #"\mathrm{Im}\,\omega"#, size: 9.5, color: Theme.unstable, at: CGPoint(x: centre.x, y: 8))
        context.draw(math: #"\mathrm{Re}\,\omega"#, size: 9.5, color: Theme.cyan, at: CGPoint(x: size.width - 5, y: centre.y - 9), anchor: .trailing)

        for i in 1...26 {
            let sample = point(3.2 * Double(i) / 26, time: time)
            if sample.isUnstable {
                let dy = CGFloat(min(sample.growthRate / scale, 1.05)) * radius
                context.fill(Path(ellipseIn: CGRect(x: centre.x - 3.2, y: centre.y - dy - 3.2, width: 6.4, height: 6.4)), with: .color(Theme.unstable.opacity(0.88)))
                context.fill(Path(ellipseIn: CGRect(x: centre.x - 3.2, y: centre.y + dy - 3.2, width: 6.4, height: 6.4)), with: .color(Theme.unstable.opacity(0.60)))
            } else {
                let dx = CGFloat(min(sample.frequency / scale, 1.15)) * radius
                context.fill(Path(ellipseIn: CGRect(x: centre.x + dx - 2.3, y: centre.y - 2.3, width: 4.6, height: 4.6)), with: .color(Theme.cyan.opacity(0.80)))
                context.fill(Path(ellipseIn: CGRect(x: centre.x - dx - 2.3, y: centre.y - 2.3, width: 4.6, height: 4.6)), with: .color(Theme.cyan.opacity(0.80)))
            }
        }
    }
}
