import SwiftUI
import WaveLabCore

/// Controls for the focused wave session: what to simulate, on what grid, how
/// fast, with which parameters, how to draw it and how to export it.
struct Sidebar: View {
    @Bindable var app: AppModel

    var body: some View {
        let session = app.waves.focused
        SidebarColumn {
            dimensionSection(session)
            modelSection(session)
            TransportSection(stage: app.waves, dropHelp: "Add a pulse at the centre",
                             compareHelp: "Run a second preset next to this one (C). Click a pane to choose which one the controls act on.") {
                session.poke(x: 0.5, strength: 0.72)
            }
            PresetSection(title: "PRESETS", presets: session.model.presets, selectedID: session.presetID,
                          note: session.model.note(session.parameters, dimension: session.dimension, time: session.diagnostics.time)) {
                session.apply(preset: $0)
            }
            ParameterSection(parameters: session.model.parameters, value: { session.parameters[$0.id] },
                             badge: { badge($0, value: $1, session: session) }, set: { session.set(parameter: $0, to: $1) })
            viewSection(session)
            ExportSection(recorder: app.recorder)
        }
    }

    // MARK: - Lattice

    private func dimensionSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("DIMENSION")
            ChoiceRow(values: Array(1...4), selected: session.dimension, font: .system(size: 12.5, weight: .bold, design: .monospaced),
                      isEnabled: { session.model.supportedDimensions.contains($0) }, label: { "\($0)D" }) {
                session.select(dimension: $0)
            }

            SectionHeader("GRID")
            ChoiceRow(values: LatticeShape.resolutions(dimension: session.dimension), selected: session.resolution,
                      label: { gridLabel(resolution: $0, dimension: session.dimension) }) {
                session.select(resolution: $0)
            }
            HStack(spacing: 4) {
                Text("Stable step")
                MathText(#"\Delta t"#, size: 10.5, color: Theme.inkMuted)
                Text(String(format: "= %.2e, set by the grid spacing squared.", session.stableTimeStep))
            }
            .font(.system(size: 10))
            .foregroundStyle(Theme.inkMuted)

            if session.dimension == 4 {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Slice along the fourth axis").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.expansion)
                        Spacer()
                        HStack(spacing: 4) {
                            MathText("w", size: 11, color: Theme.ink)
                            Text(String(format: "= %+.2f L", session.wSlice - 0.5))
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                        }
                    }
                    Slider(value: Binding(get: { session.wSlice }, set: { session.wSlice = $0 }), in: 0...0.999).tint(Theme.expansion)
                }
                .padding(9)
                .background(Theme.expansion.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    private func modelSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("MODEL")
            ChoiceRow(values: app.registry.models.map(\.id), selected: session.model.id, color: Color(red: 0.48, green: 0.62, blue: 1.0),
                      font: .system(size: 11, weight: .semibold), help: { app.registry.model(id: $0)?.tagline ?? "" },
                      label: { app.registry.model(id: $0)?.shortName ?? $0 }) {
                app.select(model: $0)
            }
        }
    }

    private func badge(_ parameter: ParameterDescriptor, value: Double, session: SimulationSession) -> (text: String, color: Color)? {
        switch parameter.role {
        case .focusing:
            if value > 0.04 { return ("FOCUSING", Theme.orange) }
            if value < -0.04 { return ("DEFOCUSING", Theme.cyan) }
            return ("LINEAR", Theme.inkMuted)
        case .seedWavenumber:
            let unstable = session.model.dispersion(k: value, session.parameters, dimension: session.dimension, time: 0).isUnstable
            return unstable ? ("GROWS", Theme.unstable) : ("STABLE", Theme.total)
        case .expansion:
            return value > 0 ? ("EXPANDING", Theme.expansion) : ("STATIC", Theme.inkMuted)
        case .neutral, .collapse, .confinement:
            return nil
        }
    }

    // MARK: - View

    private func viewSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            SectionHeader("VIEW")
            if session.isExpanding {
                SidebarToggle(label: "Physical coordinates (stretch with a)", isOn: $app.physicalView, tint: Theme.expansion)
            }
            SidebarToggle(label: "Phase colours", isOn: $app.showPhase, tint: Color(red: 0.65, green: 0.62, blue: 1.0))
            if session.dimension == 1 {
                SidebarToggle(label: "Real part", isOn: $app.showRealPart, tint: Color(red: 0.72, green: 0.70, blue: 1.0))
                SidebarToggle(label: "Energy densities", isOn: $app.showEnergyDensities, tint: Theme.orange)
                SidebarToggle(label: "Amplitude lines A, 2A, 3A", isOn: $app.showThresholds, tint: Theme.gold)
            }
        }
    }
}
