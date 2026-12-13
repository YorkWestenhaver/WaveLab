import AppKit
import SwiftUI
import WaveLabCore

// The sections a sidebar is built from. Each page's sidebar composes these
// and adds whatever only it needs.

/// The column a page's controls sit in.
struct SidebarColumn<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) { content }
                .padding(12)
        }
        .frame(width: 320)
        .background(Theme.sidebar)
        .overlay(alignment: .leading) { Rectangle().fill(Theme.hairline).frame(width: 1) }
    }
}

/// A row of equal tiles to choose one value from.
struct ChoiceRow<Value: Hashable>: View {
    let values: [Value]
    let selected: Value
    var color: Color = Theme.cyan
    var font: Font = .system(size: 11, weight: .semibold, design: .monospaced)
    var isEnabled: (Value) -> Bool = { _ in true }
    var help: (Value) -> String = { _ in "" }
    let label: (Value) -> String
    let select: (Value) -> Void

    var body: some View {
        HStack(spacing: 6) {
            ForEach(values, id: \.self) { value in
                let enabled = isEnabled(value)
                Button {
                    select(value)
                } label: {
                    Text(label(value)).font(font).lineLimit(1)
                        .tile(active: selected == value, color: color)
                        .opacity(enabled ? 1 : 0.35)
                }
                .buttonStyle(.plain)
                .disabled(!enabled)
                .help(help(value))
            }
        }
    }
}

struct SidebarIconButton: View {
    let symbol: String
    let help: String
    var active = false
    var color: Color = Theme.ink
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12, weight: .semibold))
                .frame(width: 34, height: 29)
                .background((active ? color.opacity(0.28) : Theme.subtleFill), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(active ? color : Theme.hairline, lineWidth: active ? 1.2 : 1))
                .foregroundStyle(color)
        }
        .buttonStyle(.plain)
        .help(help)
    }
}

struct SidebarToggle: View {
    let label: String
    @Binding var isOn: Bool
    let tint: Color

    var body: some View {
        Toggle(isOn: $isOn) {
            Text(label).font(.system(size: 11, weight: .medium)).foregroundStyle(Theme.inkSecondary)
        }
        .toggleStyle(.switch)
        .controlSize(.mini)
        .tint(tint)
    }
}

/// Play, step, reset, reverse, speed and the second pane, for any stage.
struct TransportSection<Session: StageSession>: View {
    @Bindable var stage: Stage<Session>
    let dropHelp: String
    let compareHelp: String
    let drop: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("TRANSPORT")
            HStack(spacing: 6) {
                Button {
                    stage.isPlaying.toggle()
                } label: {
                    Label(stage.isPlaying ? "Pause" : "Play", systemImage: stage.isPlaying ? "pause.fill" : "play.fill")
                        .font(.system(size: 11.5, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6.5)
                        .background(RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(stage.isPlaying ? Color(red: 0.14, green: 0.56, blue: 0.72) : Color(red: 0.18, green: 0.70, blue: 0.48)))
                        .foregroundStyle(.white)
                }
                .buttonStyle(.plain)

                SidebarIconButton(symbol: "forward.frame.fill", help: "Single step (S)") { stage.stepOnce() }
                SidebarIconButton(symbol: "arrow.counterclockwise", help: "Reset (R)") { stage.resetAll() }
                if stage.focused.allowsReverse {
                    SidebarIconButton(symbol: "backward.fill", help: "Run time backwards (B)", active: stage.isReversed, color: Theme.expansion) { stage.isReversed.toggle() }
                }
                SidebarIconButton(symbol: "drop.fill", help: dropHelp, color: Theme.orange, action: drop)
            }

            HStack(spacing: 8) {
                Text("Speed").font(.system(size: 11, weight: .medium)).foregroundStyle(Theme.inkSecondary)
                Slider(value: $stage.speed, in: 0.25...4, step: 0.25).tint(Theme.cyan)
                Text(String(format: "%.2f×", stage.speed))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(Theme.ink)
                    .frame(width: 40, alignment: .trailing)
            }

            Button {
                stage.toggleCompare()
            } label: {
                Label(stage.isComparing ? "Close the second pane" : "Compare side by side", systemImage: "rectangle.split.2x1")
                    .font(.system(size: 11, weight: .semibold))
                    .tile(active: stage.isComparing, color: Theme.total)
            }
            .buttonStyle(.plain)
            .help(compareHelp)
        }
    }
}

/// A grid of named starting points, with the chosen one's summary under it.
struct PresetSection: View {
    let title: String
    let presets: [ModelPreset]
    let selectedID: String
    /// An optional line under the summary, with inline mathematics between dollar signs.
    let note: String?
    let apply: (ModelPreset) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader(title)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                ForEach(presets) { preset in
                    Button {
                        apply(preset)
                    } label: {
                        Text(preset.name).font(.system(size: 10.5, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85)
                            .tile(active: selectedID == preset.id, color: Theme.orange)
                    }
                    .buttonStyle(.plain)
                    .help(preset.summary)
                }
            }
            if let preset = presets.first(where: { $0.id == selectedID }) {
                Text(preset.summary)
                    .font(.system(size: 10.5))
                    .foregroundStyle(Theme.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let note {
                MathProse(note, size: 10.5, color: Theme.gold.opacity(0.9))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// One slider per parameter, with its symbol, value and an optional badge.
struct ParameterSection: View {
    let parameters: [ParameterDescriptor]
    let value: (ParameterDescriptor) -> Double
    var badge: (ParameterDescriptor, Double) -> (text: String, color: Color)? = { _, _ in nil }
    let set: (ParameterDescriptor, Double) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeader("PARAMETERS")
            ForEach(parameters) { parameter in
                row(parameter)
            }
        }
    }

    private func row(_ parameter: ParameterDescriptor) -> some View {
        let current = value(parameter)
        return VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                MathText(parameter.latex, size: 13, color: Theme.cyan)
                Text(parameter.label).font(.system(size: 10.5, weight: .medium)).foregroundStyle(Theme.inkSecondary).lineLimit(1)
                Spacer()
                if let badge = badge(parameter, current) {
                    Text(badge.text)
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(badge.color)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(badge.color.opacity(0.16), in: Capsule())
                }
                Text(String(format: parameter.format, current))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(Theme.ink)
            }
            Slider(value: Binding(get: { current }, set: { set(parameter, $0) }), in: parameter.range, step: parameter.step)
                .tint(Theme.tint(parameter.role, value: current))
                .help(parameter.help)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(Theme.subtleFill, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.hairline, lineWidth: 1))
    }
}

/// Video and stills of the stage.
struct ExportSection: View {
    let recorder: FrameRecorder

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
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
            SidebarToggle(label: "One video frame per simulation frame",
                          isOn: Binding(get: { recorder.lockToSimulation }, set: { recorder.lockToSimulation = $0 }), tint: Theme.unstable)
                .help("Keeps playback smooth for grids too heavy to run at display speed.")
            if let status = recorder.status {
                HStack(spacing: 6) {
                    Text(status).font(.system(size: 10)).foregroundStyle(Theme.inkMuted).lineLimit(2)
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
}
