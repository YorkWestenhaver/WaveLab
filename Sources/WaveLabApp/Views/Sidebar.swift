import AppKit
import SwiftUI
import WaveLabCore

/// Controls for the focused session: what to simulate, on what grid, how
/// fast, with which parameters, how to draw it and how to export it.
struct Sidebar: View {
    @Bindable var app: AppModel

    var body: some View {
        let session = app.focused
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                dimensionSection(session)
                modelSection(session)
                transportSection
                presetSection(session)
                parameterSection(session)
                viewSection(session)
                exportSection
            }
            .padding(12)
        }
        .frame(width: 320)
        .background(Theme.sidebar)
        .overlay(alignment: .leading) { Rectangle().fill(Color.white.opacity(0.10)).frame(width: 1) }
    }

    // MARK: - Lattice

    private func dimensionSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("DIMENSION")
            HStack(spacing: 6) {
                ForEach(1...4, id: \.self) { dimension in
                    let supported = session.model.supportedDimensions.contains(dimension)
                    Button {
                        session.select(dimension: dimension)
                    } label: {
                        Text("\(dimension)D").font(.system(size: 12.5, weight: .bold, design: .monospaced))
                            .tile(active: session.dimension == dimension)
                            .opacity(supported ? 1 : 0.35)
                    }
                    .buttonStyle(.plain)
                    .disabled(!supported)
                }
            }

            SectionHeader("GRID")
            HStack(spacing: 6) {
                ForEach(LatticeShape.resolutions(dimension: session.dimension), id: \.self) { resolution in
                    Button {
                        session.select(resolution: resolution)
                    } label: {
                        Text(gridLabel(resolution: resolution, dimension: session.dimension))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .tile(active: session.resolution == resolution)
                    }
                    .buttonStyle(.plain)
                }
            }
            HStack(spacing: 4) {
                Text("Stable step")
                MathText(#"\Delta t"#, size: 10.5, color: Color.white.opacity(0.6))
                Text(String(format: "= %.2e, set by the grid spacing squared.", session.stableTimeStep))
            }
            .font(.system(size: 10))
            .foregroundStyle(Color.white.opacity(0.5))

            if session.dimension == 4 {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Slice along the fourth axis").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.expansion)
                        Spacer()
                        HStack(spacing: 4) {
                            MathText("w", size: 11, color: .white)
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
            HStack(spacing: 6) {
                ForEach(app.registry.models, id: \.id) { model in
                    Button {
                        app.select(model: model.id)
                    } label: {
                        Text(model.shortName).font(.system(size: 11, weight: .semibold)).lineLimit(1)
                            .tile(active: session.model.id == model.id, color: Color(red: 0.48, green: 0.62, blue: 1.0))
                    }
                    .buttonStyle(.plain)
                    .help(model.tagline)
                }
            }
        }
    }

    // MARK: - Transport

    private var transportSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("TRANSPORT")
            HStack(spacing: 6) {
                Button {
                    app.isPlaying.toggle()
                } label: {
                    Label(app.isPlaying ? "Pause" : "Play", systemImage: app.isPlaying ? "pause.fill" : "play.fill")
                        .font(.system(size: 11.5, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6.5)
                        .background(RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(app.isPlaying ? Color(red: 0.14, green: 0.56, blue: 0.72) : Color(red: 0.18, green: 0.70, blue: 0.48)))
                        .foregroundStyle(.white)
                }
                .buttonStyle(.plain)

                iconButton("forward.frame.fill", help: "Single step (S)") { app.stepOnce() }
                iconButton("arrow.counterclockwise", help: "Reset (R)") { app.resetAll() }
                iconButton("backward.fill", help: "Run time backwards (B)", active: app.isReversed, color: Theme.expansion) { app.isReversed.toggle() }
                iconButton("drop.fill", help: "Add a pulse at the centre", color: Theme.orange) { app.focused.poke(x: 0.5, strength: 0.72) }
            }

            HStack(spacing: 8) {
                Text("Speed").font(.system(size: 11, weight: .medium)).foregroundStyle(Color.white.opacity(0.72))
                Slider(value: $app.speed, in: 0.25...4, step: 0.25).tint(Theme.cyan)
                Text(String(format: "%.2f×", app.speed))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .frame(width: 40, alignment: .trailing)
            }

            Button {
                app.toggleCompare()
            } label: {
                Label(app.isComparing ? "Close the second pane" : "Compare side by side", systemImage: "rectangle.split.2x1")
                    .font(.system(size: 11, weight: .semibold))
                    .tile(active: app.isComparing, color: Theme.total)
            }
            .buttonStyle(.plain)
            .help("Run a second preset next to this one (C). Click a pane to choose which one the controls act on.")
        }
    }

    private func iconButton(_ symbol: String, help: String, active: Bool = false, color: Color = .white, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12, weight: .semibold))
                .frame(width: 34, height: 29)
                .background((active ? color.opacity(0.45) : Color.white.opacity(0.08)), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(active ? color : .clear, lineWidth: 1.2))
                .foregroundStyle(color)
        }
        .buttonStyle(.plain)
        .help(help)
    }

    // MARK: - Physics

    private func presetSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("PRESETS")
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                ForEach(session.model.presets) { preset in
                    Button {
                        session.apply(preset: preset)
                    } label: {
                        Text(preset.name).font(.system(size: 10.5, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85)
                            .tile(active: session.presetID == preset.id, color: Theme.orange)
                    }
                    .buttonStyle(.plain)
                    .help(preset.summary)
                }
            }
            if let preset = session.preset {
                Text(preset.summary)
                    .font(.system(size: 10.5))
                    .foregroundStyle(Color.white.opacity(0.62))
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let note = session.model.note(session.parameters, dimension: session.dimension, time: session.diagnostics.time) {
                MathProse(note, size: 10.5, color: Theme.gold.opacity(0.9))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func parameterSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("PARAMETERS")
            ForEach(session.model.parameters) { parameter in
                parameterRow(parameter, session: session)
            }
        }
    }

    private func parameterRow(_ parameter: ParameterDescriptor, session: SimulationSession) -> some View {
        let value = session.parameters[parameter.id]
        let tint = Theme.tint(parameter.role, value: value)
        return VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                MathText(parameter.latex, size: 13, color: Theme.cyan)
                Text(parameter.label).font(.system(size: 10.5, weight: .medium)).foregroundStyle(Color.white.opacity(0.84)).lineLimit(1)
                Spacer()
                if let badge = badge(parameter, value: value, session: session) {
                    Text(badge.text)
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(badge.color)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(badge.color.opacity(0.16), in: Capsule())
                }
                Text(String(format: parameter.format, value))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
            }
            Slider(value: Binding(get: { value }, set: { session.set(parameter: parameter, to: $0) }), in: parameter.range, step: parameter.step)
                .tint(tint)
                .help(parameter.help)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.07), lineWidth: 1))
    }

    private func badge(_ parameter: ParameterDescriptor, value: Double, session: SimulationSession) -> (text: String, color: Color)? {
        switch parameter.role {
        case .focusing:
            if value > 0.04 { return ("FOCUSING", Theme.orange) }
            if value < -0.04 { return ("DEFOCUSING", Theme.cyan) }
            return ("LINEAR", Color.white.opacity(0.6))
        case .seedWavenumber:
            let unstable = session.model.dispersion(k: value, session.parameters, dimension: session.dimension, time: 0).isUnstable
            return unstable ? ("GROWS", Theme.unstable) : ("STABLE", Theme.total)
        case .expansion:
            return value > 0 ? ("EXPANDING", Theme.expansion) : ("STATIC", Color.white.opacity(0.6))
        case .neutral, .collapse, .confinement:
            return nil
        }
    }

    // MARK: - View and export

    private func viewSection(_ session: SimulationSession) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            SectionHeader("VIEW")
            if session.isExpanding {
                toggle("Physical coordinates (stretch with a)", isOn: $app.physicalView, tint: Theme.expansion)
            }
            toggle("Phase colours", isOn: $app.showPhase, tint: Color(red: 0.65, green: 0.62, blue: 1.0))
            if session.dimension == 1 {
                toggle("Real part", isOn: $app.showRealPart, tint: Color(red: 0.72, green: 0.70, blue: 1.0))
                toggle("Energy densities", isOn: $app.showEnergyDensities, tint: Theme.orange)
                toggle("Amplitude lines A, 2A, 3A", isOn: $app.showThresholds, tint: Theme.gold)
            }
        }
    }

    private var exportSection: some View {
        let recorder = app.recorder
        return VStack(alignment: .leading, spacing: 7) {
            SectionHeader("EXPORT")
            HStack(spacing: 6) {
                Button {
                    recorder.toggleRecording()
                } label: {
                    Label(recorder.isRecording ? String(format: "Stop  %.1f s", Double(recorder.frameCount) / 60) : "Record video",
                          systemImage: recorder.isRecording ? "stop.circle.fill" : "record.circle")
                        .font(.system(size: 11, weight: .semibold))
                        .monospacedDigit()
                        .tile(active: recorder.isRecording, color: Theme.unstable)
                }
                .buttonStyle(.plain)
                .help("Records the stage as an HEVC movie in Movies/WaveLab.")

                Button {
                    recorder.requestStill()
                } label: {
                    Label("Still", systemImage: "camera.fill").font(.system(size: 11, weight: .semibold)).tile(active: false)
                }
                .buttonStyle(.plain)
                .frame(width: 84)
                .help("Saves the stage as a PNG in Pictures/WaveLab.")
            }
            toggle("One video frame per simulation frame", isOn: Binding(get: { recorder.lockToSimulation }, set: { recorder.lockToSimulation = $0 }), tint: Theme.unstable)
                .help("Keeps playback smooth for grids too heavy to run at display speed.")
            if let status = recorder.status {
                HStack(spacing: 6) {
                    Text(status).font(.system(size: 10)).foregroundStyle(Color.white.opacity(0.62)).lineLimit(2)
                    Spacer(minLength: 0)
                    if let url = recorder.lastOutput, !recorder.isRecording {
                        Button("Show") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                            .buttonStyle(.link)
                            .font(.system(size: 10, weight: .semibold))
                    }
                }
            }
        }
    }

    private func toggle(_ label: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Toggle(isOn: isOn) {
            Text(label).font(.system(size: 11, weight: .medium)).foregroundStyle(Color.white.opacity(0.84))
        }
        .toggleStyle(.switch)
        .controlSize(.mini)
        .tint(tint)
    }
}
