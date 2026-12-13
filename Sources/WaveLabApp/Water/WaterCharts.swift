import SwiftUI
import WaveLabCore

/// The two instrument panels under the water stage, for the focused session:
/// the method's series against time, and the measured spectrum with the
/// dispersion relation, or the method's profile when it reports no spectrum.
struct WaterCharts: View {
    let app: AppModel
    let session: WaterSession

    var body: some View {
        HStack(spacing: 10) {
            SeriesPanel(highlight: app.waterToken?.highlight ?? .none, session: session)
            if session.diagnostics.measurement.spectrum.isEmpty, let profile = session.diagnostics.measurement.profile {
                ProfilePanel(profile: profile)
            } else {
                WaterSpectrumPanel(highlighted: app.waterToken?.highlight == .dispersionSpectrum, session: session)
            }
        }
    }
}

/// A label format that suits values of this size: energies and heights here
/// range from a puddle's to a storm's.
private func scaleFormat(_ peak: Double) -> String {
    peak >= 10 ? "%+.0f" : (peak >= 0.1 ? "%+.2f" : (peak >= 1e-3 ? "%+.3f" : "%+.0e"))
}

private func draw(_ lines: [ChartLine], in context: GraphicsContext, size: CGSize) {
    let peak = lines.flatMap(\.values).map(abs).max() ?? 0
    context.draw(lines: lines, size: size, minimumSpan: max(peak, 1e-9), labelFormat: scaleFormat(peak))
}

private func color(_ role: DiagnosticSeries.Role) -> Color {
    switch role {
    case .kinetic: return Theme.kinetic
    case .potential: return Theme.potential
    case .total: return Theme.total
    case .other: return Theme.gold
    }
}

// MARK: - Series

private struct SeriesPanel: View {
    @Environment(\.colorScheme) private var colorScheme
    let highlight: HighlightTarget
    let session: WaterSession

    var body: some View {
        let d = session.diagnostics
        let series = session.method.series
        let _ = colorScheme

        VStack(alignment: .leading, spacing: 6) {
            ChartHeader(title: "ENERGY") {
                if let conserved = session.method.conservedSeries, series.indices.contains(conserved) {
                    Badge(text: String(format: "\(series[conserved].name) holds · drift %.1e", d.relativeDrift(series: conserved)),
                          icon: "checkmark.seal.fill", color: Theme.total)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 12) {
                ForEach(Array(series.enumerated()), id: \.element.id) { index, entry in
                    ChartLegend(latex: entry.latex, value: d.measurement.values.indices.contains(index) ? String(format: entry.format, d.measurement.values[index]) : "–",
                                color: color(entry.role))
                }
                Spacer()
            }

            Canvas { context, size in
                draw(lines(series), in: context, size: size)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .chartWell()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .panel(highlighted: [.totalHamiltonian, .dispersionKinetic, .nonlinearityPotential].contains(highlight) ? Theme.total : nil)
    }

    private func lines(_ series: [DiagnosticSeries]) -> [ChartLine] {
        series.enumerated().flatMap { index, entry -> [ChartLine] in
            let values = session.history.map { $0.values.indices.contains(index) ? $0.values[index] : 0 }
            let selected = (entry.role == .kinetic && highlight == .dispersionKinetic) || (entry.role == .potential && highlight == .nonlinearityPotential)
                || (entry.role == .total && highlight == .totalHamiltonian)
            let width: CGFloat = (entry.role == .total ? 2.3 : 1.7) + (selected ? 0.9 : 0)
            let line = ChartLine(values: values, color: color(entry.role), width: width)
            return entry.role == .total ? [ChartLine(values: values, color: color(entry.role), width: width + 3, opacity: 0.18), line] : [line]
        }
    }
}

// MARK: - Profile

/// What a method without a spectrum shows: curves across the box.
private struct ProfilePanel: View {
    @Environment(\.colorScheme) private var colorScheme
    let profile: WaterProfile

    var body: some View {
        let _ = colorScheme

        VStack(alignment: .leading, spacing: 6) {
            ChartHeader(title: profile.title) { EmptyView() }

            HStack(alignment: .firstTextBaseline, spacing: 12) {
                ForEach(Array(profile.curves.enumerated()), id: \.offset) { _, curve in
                    ChartLegend(latex: curve.latex, color: color(curve.role))
                }
                Spacer()
            }

            Canvas { context, size in
                // References last, so they lie over what they are compared with.
                let curves = profile.curves.filter { !$0.isReference } + profile.curves.filter(\.isReference)
                draw(curves.map { ChartLine(values: $0.values.map(Double.init), color: color($0.role), width: $0.role == .total ? 2.3 : 1.7,
                                            dash: $0.isReference ? [5, 4] : []) },
                     in: context, size: size)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .chartWell()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .panel(highlighted: nil)
    }
}

// MARK: - Spectrum and dispersion

private struct WaterSpectrumPanel: View {
    @Environment(\.colorScheme) private var colorScheme
    let highlighted: Bool
    let session: WaterSession

    var body: some View {
        let d = session.diagnostics
        let method = session.method
        let peak = peakWavenumber(d)
        // A method with no waves has no dispersion relation to draw.
        let hasDispersion = method.frequency(k: 1, session.parameters) != nil
        let _ = colorScheme

        VStack(alignment: .leading, spacing: 6) {
            ChartHeader(title: hasDispersion ? "SPECTRUM AND DISPERSION" : "SPECTRUM") {
                if let peak, let omega = method.frequency(k: peak, session.parameters), omega > 0 {
                    Badge(text: String(format: "peak: λ %.0f m · T %.1f s · c %.1f m/s", 2 * Double.pi / peak, 2 * Double.pi / omega, omega / peak),
                          icon: "waveform", color: Theme.cyan)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 12) {
                ChartLegend(latex: #"|A(k)|"#, color: Theme.cyan)
                if method.spectrumTarget(k: 1, binWidth: 1, session.parameters, scenario: session.scenario) != nil {
                    ChartLegend(latex: #"\sqrt{2\,S(k)\,\Delta k}"#, color: Theme.unstable)
                }
                Spacer()
                if hasDispersion { ChartLegend(latex: #"\omega(k)"#, color: Theme.gold) }
            }

            HStack(spacing: 8) {
                Canvas { context, size in
                    drawSpectrum(context, size: size, d: d)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .chartWell()

                if hasDispersion {
                    Canvas { context, size in
                        drawDispersion(context, size: size, d: d, peak: peak)
                    }
                    .frame(width: 150)
                    .frame(maxHeight: .infinity)
                    .chartWell()
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .panel(highlighted: highlighted ? Theme.unstable : nil)
    }

    /// Wavenumber of the tallest shell of the measured spectrum.
    private func peakWavenumber(_ d: WaterDiagnostics) -> Double? {
        let spectrum = d.measurement.spectrum
        guard let top = spectrum.indices.max(by: { spectrum[$0] < spectrum[$1] }), spectrum[top] > 0 else { return nil }
        return d.spectrumK(bin: top)
    }

    /// A step that puts about five round-numbered ticks on an axis of this length.
    private func tickStep(_ length: Double) -> Double {
        let raw = length / 5
        let power = pow(10, floor(log10(raw)))
        return [1, 2, 5, 10].map { $0 * power }.first { $0 >= raw } ?? raw
    }

    /// Measured amplitude per shell of wavenumber as bars, with the
    /// amplitude the scenario's spectrum prescribes drawn over them.
    private func drawSpectrum(_ context: GraphicsContext, size: CGSize, d: WaterDiagnostics) {
        let spectrum = d.measurement.spectrum
        guard !spectrum.isEmpty, d.measurement.spectrumMaxK > 0 else { return }
        let left: CGFloat = 26, right: CGFloat = 10, top: CGFloat = 10, bottom: CGFloat = 16
        let width = max(size.width - left - right, 10)
        let height = max(size.height - top - bottom, 10)
        let kMax = d.measurement.spectrumMaxK
        let binWidth = kMax / Double(spectrum.count)
        let floor = top + height

        let target = spectrum.indices.map { session.method.spectrumTarget(k: d.spectrumK(bin: $0), binWidth: binWidth, session.parameters, scenario: session.scenario) }
        let yMax = 1.15 * max(Double(spectrum.max() ?? 0), target.compactMap { $0 }.max() ?? 0, 1e-12)
        func x(_ k: Double) -> CGFloat { left + CGFloat(min(k / kMax, 1)) * width }
        func y(_ value: Double) -> CGFloat { top + CGFloat(1 - min(max(value / yMax, 0), 1)) * height }

        var base = Path()
        base.move(to: CGPoint(x: left, y: floor))
        base.addLine(to: CGPoint(x: size.width - right, y: floor))
        context.stroke(base, with: .color(Theme.hairline), lineWidth: 1)

        let barWidth = max(2.2, width / CGFloat(spectrum.count) * 0.7)
        for (bin, magnitude) in spectrum.enumerated() where magnitude > 0 {
            let barTop = y(Double(magnitude))
            guard floor - barTop > 0.5 else { continue }
            context.fill(Path(roundedRect: CGRect(x: x(d.spectrumK(bin: bin)) - barWidth / 2, y: barTop, width: barWidth, height: floor - barTop), cornerRadius: 1.5),
                         with: .color(Theme.cyan.opacity(0.68)))
        }

        var line = Path()
        var started = false
        for (bin, value) in target.enumerated() {
            guard let value else { continue }
            let point = CGPoint(x: x(d.spectrumK(bin: bin)), y: y(value))
            if started { line.addLine(to: point) } else { line.move(to: point) }
            started = true
        }
        context.stroke(line, with: .color(Theme.unstable), style: StrokeStyle(lineWidth: 2, lineJoin: .round))

        let step = tickStep(kMax)
        for tick in stride(from: 0.0, through: kMax, by: step) {
            context.draw(Text(String(format: step < 0.1 ? "%.2f" : (step < 1 ? "%.1f" : "%.0f"), tick)).font(.system(size: 8.5, design: .monospaced)).foregroundStyle(Theme.inkMuted),
                         at: CGPoint(x: x(tick), y: size.height - 6), anchor: .center)
        }
        context.draw(math: "k", size: 10, color: Theme.inkMuted, at: CGPoint(x: size.width - 6, y: size.height - 7), anchor: .trailing)
    }

    /// ω against k over the same range as the spectrum, with the measured peak marked.
    private func drawDispersion(_ context: GraphicsContext, size: CGSize, d: WaterDiagnostics, peak: Double?) {
        let kMax = d.measurement.spectrumMaxK
        guard kMax > 0, let top = session.method.frequency(k: kMax, session.parameters), top > 0 else { return }
        let left: CGFloat = 10, right: CGFloat = 10, upper: CGFloat = 16, bottom: CGFloat = 16
        let width = max(size.width - left - right, 10)
        let height = max(size.height - upper - bottom, 10)
        func point(_ k: Double, _ omega: Double) -> CGPoint {
            CGPoint(x: left + CGFloat(k / kMax) * width, y: upper + CGFloat(1 - omega / (1.08 * top)) * height)
        }

        var axes = Path()
        axes.move(to: CGPoint(x: left, y: upper))
        axes.addLine(to: CGPoint(x: left, y: upper + height))
        axes.addLine(to: CGPoint(x: left + width, y: upper + height))
        context.stroke(axes, with: .color(Theme.hairline), lineWidth: 1)

        var curve = Path()
        for i in 0...64 {
            let k = kMax * Double(i) / 64
            let p = point(k, session.method.frequency(k: k, session.parameters) ?? 0)
            if i == 0 { curve.move(to: p) } else { curve.addLine(to: p) }
        }
        context.stroke(curve, with: .color(Theme.gold), style: StrokeStyle(lineWidth: 2, lineJoin: .round))

        if let peak, let omega = session.method.frequency(k: peak, session.parameters) {
            let p = point(peak, omega)
            // The line from the origin has slope c, the phase speed at the peak.
            var chord = Path()
            chord.move(to: point(0, 0))
            chord.addLine(to: p)
            context.stroke(chord, with: .color(Theme.cyan.opacity(0.6)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
            context.fill(Path(ellipseIn: CGRect(x: p.x - 3.5, y: p.y - 3.5, width: 7, height: 7)), with: .color(Theme.cyan))
        }
        context.draw(math: #"\omega"#, size: 10, color: Theme.gold, at: CGPoint(x: left + 4, y: 8), anchor: .leading)
        context.draw(math: "k", size: 10, color: Theme.inkMuted, at: CGPoint(x: size.width - 6, y: size.height - 7), anchor: .trailing)
    }
}
