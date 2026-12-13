import SwiftUI
import WaveLabCore

/// The Water page: the water methods, one scenario at a time.
struct WaterPage: View {
    @Bindable var app: AppModel

    var body: some View {
        let session = app.water.focused
        StagePage(app: app, stage: app.water) {
            EquationBar(app: app, description: session.method, selected: $app.waterToken, time: session.diagnostics.time,
                        simulationMilliseconds: session.diagnostics.gpuMilliseconds) { readout($0, session: session) }
        } overlay: { session, index in
            WaterPaneOverlay(app: app, session: session, index: index)
        } charts: {
            WaterCharts(app: app, session: session)
        } sidebar: {
            WaterSidebar(app: app)
        }
    }

    /// The live number that goes with a term: the series the term stands
    /// for, or else what the method reads out over the pane.
    private func readout(_ target: HighlightTarget, session: WaterSession) -> String {
        let d = session.diagnostics
        let role: DiagnosticSeries.Role?
        switch target {
        case .dispersionKinetic: role = .kinetic
        case .nonlinearityPotential, .gravityPotential: role = .potential
        case .totalHamiltonian: role = .total
        case .none, .timeEvolution, .dispersionSpectrum, .trapOrExpansion: role = nil
        }
        if let role, let index = session.method.series.firstIndex(where: { $0.role == role }), d.measurement.values.indices.contains(index) {
            let series = session.method.series[index]
            let value = "$\(series.latex)$ = " + String(format: series.format, d.measurement.values[index])
            return index == session.method.conservedSeries ? value + String(format: "   drift %.1e", d.relativeDrift(series: index)) : value
        }
        return d.measurement.readouts.map { "$\($0.latex)$ = \($0.text)" }.joined(separator: "   ")
    }
}

/// What is drawn over one pane of the water stage: what it runs, the
/// method's readouts and, when comparing, which pane the controls act on.
private struct WaterPaneOverlay: View {
    let app: AppModel
    let session: WaterSession
    let index: Int

    var body: some View {
        let d = session.diagnostics
        let focused = app.water.isComparing && app.water.focusedIndex == index

        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 5) {
                    PaneTitle(name: session.scenario.name,
                              detail: "\(session.method.shortName) · \(gridLabel(resolution: session.resolution, dimension: session.dimension))", focused: focused)
                    TierBadge(tier: session.method.tier).padding(.leading, 4)
                }

                Spacer(minLength: 4)

                VStack(alignment: .trailing, spacing: 5) {
                    ForEach(d.measurement.readouts, id: \.latex) { readout in
                        HStack(spacing: 5) {
                            MathText(readout.latex, size: 11.5, color: .white)
                            Text("= \(readout.text)")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.black.opacity(0.58), in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))
                    }
                    PaceBadge(pace: session.pace)
                }
            }
            .padding(10)

            Spacer(minLength: 0)

            if let failure = d.measurement.failure {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.gold)
                    Text(failure).font(.system(size: 11.5, weight: .semibold)).foregroundStyle(.white)
                    Spacer()
                    Button("Reset") { session.reset() }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(Color(red: 0.32, green: 0.08, blue: 0.14).opacity(0.92), in: RoundedRectangle(cornerRadius: 9))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.unstable, lineWidth: 1.2))
                .padding(14)
            } else {
                Text("drag to turn · scroll to zoom · right-click to drop")
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.62))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(Color.black.opacity(0.45), in: Capsule())
                    .padding(.horizontal, 10)
                    .padding(.bottom, 8)
            }
        }
        .paneFrame(focused: focused)
        .allowsHitTesting(d.failed)
    }
}

/// Says how faithful a method is meant to be.
struct TierBadge: View {
    let tier: WaterTier

    var body: some View {
        switch tier {
        case .game: Badge(text: tier.rawValue, icon: "gamecontroller.fill", color: Theme.gold)
        case .accurate: Badge(text: tier.rawValue, icon: "scope", color: Theme.total)
        }
    }
}
