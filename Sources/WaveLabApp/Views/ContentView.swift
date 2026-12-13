import SwiftUI
import WaveLabCore

struct ContentView: View {
    @State private var app = AppModel()

    var body: some View {
        Group {
            switch app.activePage {
            case .simulation: WavePage(app: app)
            case .water: WaterPage(app: app)
            case .notes: NotesView(app: app)
            }
        }
        .frame(minWidth: 1180, minHeight: 760)
    }
}

/// The layout every simulating page shares: the equation bar across the top,
/// the stage with an overlay per pane, the instrument panels under it and the
/// controls on the right. The transport keys work on the page's stage.
struct StagePage<Session: StageSession, Bar: View, Overlay: View, Charts: View, Side: View>: View {
    let app: AppModel
    let stage: Stage<Session>
    @ViewBuilder let bar: Bar
    @ViewBuilder let overlay: (Session, Int) -> Overlay
    @ViewBuilder let charts: Charts
    @ViewBuilder let sidebar: Side
    /// Handles a key the transport does not use. Returns true when it did.
    var onKey: (String) -> Bool = { _ in false }

    var body: some View {
        VStack(spacing: 0) {
            bar
            HStack(spacing: 0) {
                VStack(spacing: 10) {
                    ZStack {
                        StageView(app: app, stage: stage)
                        HStack(spacing: stagePaneGap) {
                            ForEach(Array(stage.sessions.enumerated()), id: \.element.id) { index, session in
                                overlay(session, index)
                            }
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .frame(maxWidth: .infinity)
                    .frame(minHeight: 360, maxHeight: .infinity)

                    charts.frame(height: 218)
                }
                .padding(12)
                .background(Theme.stage)

                sidebar
            }
        }
        .onKeyPress(.space) {
            stage.isPlaying.toggle()
            return .handled
        }
        .onKeyPress(characters: .alphanumerics) { press in
            switch press.characters.lowercased() {
            case "r": stage.resetAll()
            case "s": stage.stepOnce()
            case "c": stage.toggleCompare()
            case "b": if stage.focused.allowsReverse { stage.isReversed.toggle() }
            default: return onKey(press.characters) ? .handled : .ignored
            }
            return .handled
        }
    }
}

// MARK: - What every pane overlay shares

/// The capsule naming what a pane shows.
struct PaneTitle: View {
    let name: String
    let detail: String
    let focused: Bool

    var body: some View {
        HStack(spacing: 6) {
            Text(name)
                .font(.system(size: 11, weight: .bold))
                .foregroundStyle(.white)
            Text("· \(detail)")
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Color.white.opacity(0.68))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(Color.black.opacity(0.58), in: Capsule())
        .overlay(Capsule().stroke(focused ? Theme.cyan : Color.white.opacity(0.14), lineWidth: focused ? 1.5 : 1))
    }
}

/// Shown when a simulation is too heavy to keep up with the display.
struct PaceBadge: View {
    let pace: Double

    var body: some View {
        if pace < 0.9 {
            Badge(text: String(format: "%.0f%% of display speed", pace * 100), icon: "tortoise.fill", color: Color.white.opacity(0.8))
        }
    }
}

extension View {
    /// Fills the pane and outlines it, brighter when it has the focus.
    func paneFrame(focused: Bool) -> some View {
        frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .overlay(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .stroke(focused ? Theme.cyan.opacity(0.7) : Color.white.opacity(0.13), lineWidth: focused ? 1.5 : 1)
            )
    }
}
