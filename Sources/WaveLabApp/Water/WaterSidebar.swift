import SwiftUI
import WaveLabCore

/// Controls for the focused water session: which method, on what grid, which
/// scenario, with which parameters, how to draw it and how to export it.
struct WaterSidebar: View {
    @Bindable var app: AppModel

    var body: some View {
        let session = app.water.focused
        SidebarColumn {
            methodSection(session)
            gridSection(session)
            TransportSection(stage: app.water, dropHelp: "Drop a bump at the centre",
                             compareHelp: "Run the same scenario in another method next to this one, or this method's next scenario (C). Click a pane to choose which one the controls act on.") {
                session.disturb(at: .zero, strength: 1)
            }
            PresetSection(title: "SCENARIO", presets: session.method.presets, selectedID: session.scenario.id,
                          note: session.method.note(session.parameters, scenario: session.scenario)) {
                session.apply(preset: $0)
            }
            ParameterSection(parameters: session.method.parameters, value: { session.parameters[$0.id] }, set: { session.set(parameter: $0, to: $1) })
            viewSection(session)
            ExportSection(recorder: app.recorder)
        }
    }

    private func methodSection(_ session: WaterSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("METHOD")
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                ForEach(app.waterRegistry.methods, id: \.id) { method in
                    Button {
                        app.select(method: method.id)
                    } label: {
                        Text(method.shortName).font(.system(size: 11, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85)
                            .tile(active: session.method.id == method.id, color: Color(red: 0.48, green: 0.62, blue: 1.0))
                    }
                    .buttonStyle(.plain)
                    .help(method.tagline)
                }
            }
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                TierBadge(tier: session.method.tier)
                Text(session.method.tagline)
                    .font(.system(size: 10.5))
                    .foregroundStyle(Theme.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func gridSection(_ session: WaterSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if session.method.supportedDimensions.count > 1 {
                SectionHeader("DIMENSION")
                ChoiceRow(values: session.method.supportedDimensions, selected: session.dimension,
                          font: .system(size: 12.5, weight: .bold, design: .monospaced), label: { "\($0)D" }) {
                    session.select(dimension: $0)
                }
            }
            SectionHeader(session.method.resolutionHeading)
            ChoiceRow(values: session.method.resolutions(dimension: session.dimension), selected: session.resolution,
                      label: { session.method.resolutionLabel($0, dimension: session.dimension) ?? gridLabel(resolution: $0, dimension: session.dimension) }) {
                session.select(resolution: $0)
            }
            Text(session.method.resolutionNote(session.resolution, dimension: session.dimension, session.parameters)
                 ?? String(format: "One cell is %.2f m across.", session.shape.dx(axis: 0)))
                .font(.system(size: 10))
                .foregroundStyle(Theme.inkMuted)
        }
    }

    private func viewSection(_ session: WaterSession) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            SectionHeader("VIEW")
            SidebarToggle(label: session.viewHandler?.dataViewLabel ?? "Colour by height", isOn: $app.waterDataView, tint: Theme.orange)
            if session.viewHandler?.hasVerticalScale ?? true {
                verticalScale
            }
        }
    }

    private var verticalScale: some View {
        HStack(spacing: 8) {
            Text("Vertical scale").font(.system(size: 11, weight: .medium)).foregroundStyle(Theme.inkSecondary)
            Slider(value: $app.waterVerticalScale, in: 1...6, step: 0.5).tint(Theme.cyan)
            Text(String(format: "%.1f×", app.waterVerticalScale))
                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(Theme.ink)
                .frame(width: 34, alignment: .trailing)
        }
        .help("Heights are drawn this many times taller than lengths. 1 is true to scale.")
    }
}
