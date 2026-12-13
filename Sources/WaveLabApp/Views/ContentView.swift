import SwiftUI
import WaveLabCore

struct ContentView: View {
    @State private var app = AppModel()

    var body: some View {
        Group {
            if app.activePage == .simulation {
                VStack(spacing: 0) {
                    EquationBar(app: app)
                    HStack(spacing: 0) {
                        VStack(spacing: 10) {
                            ZStack {
                                StageView(app: app)
                                HStack(spacing: AppModel.paneGap) {
                                    ForEach(Array(app.sessions.enumerated()), id: \.element.id) { index, session in
                                        PaneOverlay(app: app, session: session, index: index)
                                    }
                                }
                            }
                            .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 360, maxHeight: .infinity)

                            DiagnosticsCharts(app: app)
                                .frame(height: 218)
                        }
                        .padding(12)
                        .background(Theme.stage)

                        Sidebar(app: app)
                    }
                }
            } else {
                NotesView(app: app)
            }
        }
        .frame(minWidth: 1180, minHeight: 760)
        .onKeyPress(.space) {
            guard app.activePage == .simulation else { return .ignored }
            app.isPlaying.toggle()
            return .handled
        }
        .onKeyPress(characters: CharacterSet(charactersIn: "rRsScCbB1234")) { press in
            guard app.activePage == .simulation else { return .ignored }
            switch press.characters.lowercased() {
            case "r": app.resetAll()
            case "s": app.stepOnce()
            case "c": app.toggleCompare()
            case "b": app.isReversed.toggle()
            default:
                guard let dimension = Int(press.characters), app.focused.model.supportedDimensions.contains(dimension) else { return .ignored }
                app.focused.select(dimension: dimension)
            }
            return .handled
        }
    }
}

/// What is drawn over one pane of the stage: its title, live readouts and,
/// when comparing, which pane the controls act on.
private struct PaneOverlay: View {
    let app: AppModel
    let session: SimulationSession
    let index: Int

    var body: some View {
        let d = session.diagnostics
        let isRogue = d.peakRatio >= 2
        let focused = app.isComparing && app.focusedIndex == index

        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Text(session.preset?.name ?? session.model.shortName)
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(.white)
                        Text("· \(viewName) · \(gridLabel(resolution: session.resolution, dimension: session.dimension))")
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(Color.white.opacity(0.68))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.black.opacity(0.58), in: Capsule())
                    .overlay(Capsule().stroke(focused ? Theme.cyan : Color.white.opacity(0.14), lineWidth: focused ? 1.5 : 1))

                    if session.dimension == 1 && app.showThresholds {
                        HStack(spacing: 10) {
                            thresholdTag("A", color: Color(red: 0.42, green: 0.72, blue: 0.96))
                            thresholdTag("2A", color: Color(red: 1.0, green: 0.56, blue: 0.30))
                            thresholdTag("3A", color: Color(red: 1.0, green: 0.86, blue: 0.38))
                        }
                        .padding(.leading, 6)
                    }
                }

                Spacer(minLength: 4)

                VStack(alignment: .trailing, spacing: 5) {
                    HStack(spacing: 6) {
                        if isRogue {
                            Badge(text: "ROGUE", icon: "bolt.fill", color: Theme.gold)
                        }
                        HStack(spacing: 5) {
                            MathText(#"\max|\psi|"#, size: 11.5, color: isRogue ? Theme.gold : .white)
                            Text(String(format: "= %.2f  (%.2f× A)", physical ? d.physicalMaxAmplitude : d.maxAmplitude, d.peakRatio))
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(isRogue ? Theme.gold : .white)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color.black.opacity(0.58), in: Capsule())
                        .overlay(Capsule().stroke(isRogue ? Theme.gold.opacity(0.6) : Color.white.opacity(0.14), lineWidth: 1))
                    }
                    if session.isExpanding {
                        HStack(spacing: 5) {
                            MathText("a(t)", size: 11, color: Theme.expansion)
                            Text(String(format: "= %.2f · %@", d.scaleFactor, physical ? "physical view" : "comoving view"))
                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(Theme.expansion)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Theme.expansion.opacity(0.15), in: Capsule())
                    }
                    if session.pace < 0.9 {
                        Badge(text: String(format: "%.0f%% of display speed", session.pace * 100), icon: "tortoise.fill", color: Color.white.opacity(0.8))
                    }
                    if d.gridScaleFraction > 1e-3 && !d.collapsed {
                        Badge(text: "Structure at grid scale: raise the grid", icon: "square.grid.3x3.fill", color: Theme.orange)
                    }
                }
            }
            .padding(10)

            Spacer(minLength: 0)

            if d.collapsed {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.gold)
                    Text("Collapse: the peak has narrowed to the grid spacing and cannot be followed further.")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(.white)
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
            } else if session.dimension == 1 {
                HStack(spacing: 5) {
                    Text("SPACE–TIME")
                    MathText(#"|\psi(x,t)|"#, size: 10, color: Color.white.opacity(0.72))
                    Text("newest at top")
                }
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundStyle(Color.white.opacity(0.72))
                .padding(.horizontal, 8)
                .padding(.vertical, 3.5)
                .background(Color.black.opacity(0.62), in: Capsule())
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(focused ? Theme.cyan.opacity(0.7) : Color.white.opacity(0.13), lineWidth: focused ? 1.5 : 1)
        )
        .allowsHitTesting(d.collapsed)
    }

    private var physical: Bool { app.physicalView && session.isExpanding }

    private var viewName: String {
        switch session.dimension {
        case 1: return "1D tank"
        case 2: return "2D surface"
        case 3: return "3D volume"
        default: return String(format: "4D slice w = %+.2f L", session.wSlice - 0.5)
        }
    }

    private func thresholdTag(_ text: String, color: Color) -> some View {
        HStack(spacing: 4) {
            Rectangle().fill(color).frame(width: 9, height: 1.5)
            MathText(text, size: 10, color: color)
        }
    }
}
