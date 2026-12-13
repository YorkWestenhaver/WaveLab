import Foundation
import Observation
import WaveLabCore

/// Top-level pages inside WaveLab.
enum AppPage: String, CaseIterable, Identifiable {
    case simulation = "Simulation"
    case notes = "Notes"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .simulation: return "waveform.path.ecg"
        case .notes: return "function"
        }
    }
}

/// Application state: the sessions on stage, the shared transport, the view
/// options and the recorder.
@MainActor
@Observable
final class AppModel {
    let context: GPUContext
    let registry = ModelRegistry.standard
    let recorder = FrameRecorder()
    let notesSettings = NotesSettings()

    private(set) var sessions: [SimulationSession]
    var focusedIndex = 0
    var activePage: AppPage = .simulation
    private var wasPlayingBeforeNotes = false

    // Transport, shared by every session on stage.
    var isPlaying = true
    var speed = 1.0
    var isReversed = false

    // View options.
    /// Draw expanding models in physical coordinates: space stretched by a(t).
    var physicalView = true
    var showPhase = true
    var showRealPart = false
    var showEnergyDensities = true
    var showThresholds = true
    var selectedToken: EquationToken?

    // Measured by the renderer.
    var framesPerSecond = 60.0
    var renderMilliseconds = 0.0

    /// Gap between panes when comparing, in points. The renderer and the
    /// overlays both lay out from it.
    static let paneGap = 10.0

    init() {
        do {
            let context = try GPUContext()
            self.context = context
            // Launch arguments choose the starting point, e.g.
            //   -model jeans_gravity -dimension 3 -grid 128 -preset cosmic_web -compare expanding_web
            let arguments = UserDefaults.standard
            func number(_ key: String) -> Int? { arguments.integer(forKey: key) > 0 ? arguments.integer(forKey: key) : nil }
            self.sessions = [try SimulationSession(context: context, registry: registry, modelID: arguments.string(forKey: "model"),
                                                   dimension: number("dimension"), resolution: number("grid"),
                                                   presetID: arguments.string(forKey: "preset"))]
        } catch {
            fatalError("WaveLab needs a Metal GPU: \(error.localizedDescription)")
        }
        selectedToken = focused.model.equation.first
        if let other = UserDefaults.standard.string(forKey: "compare") {
            openSecondPane(presetID: other)
        }
    }

    var focused: SimulationSession { sessions[min(focusedIndex, sessions.count - 1)] }
    var isComparing: Bool { sessions.count > 1 }
    var highlight: HighlightTarget { selectedToken?.highlight ?? .none }

    /// Called once per display frame.
    func frameTick() {
        guard isPlaying else { return }
        for session in sessions {
            session.advance(by: session.nominalFrameTime * speed * (isReversed ? -1 : 1))
        }
    }

    /// Pauses and advances one frame's worth.
    func stepOnce() {
        isPlaying = false
        for session in sessions {
            session.advance(by: session.nominalFrameTime * (isReversed ? -1 : 1))
        }
    }

    func resetAll() {
        for session in sessions { session.reset() }
    }

    /// Opens or closes a second pane. The second pane starts as the focused
    /// session's model, dimension and grid with the next preset in the list.
    func toggleCompare() {
        if isComparing {
            sessions = [focused]
            focusedIndex = 0
            return
        }
        let presets = focused.model.presets
        let current = presets.firstIndex { $0.id == focused.presetID } ?? 0
        openSecondPane(presetID: presets[(current + 1) % presets.count].id)
    }

    private func openSecondPane(presetID: String) {
        let first = focused
        guard let second = try? SimulationSession(context: context, registry: registry, modelID: first.model.id,
                                                  dimension: first.dimension, resolution: first.resolution, presetID: presetID) else { return }
        second.camera = first.camera
        sessions = [first, second]
        first.reset()
        focusedIndex = 1
    }

    func select(page: AppPage) {
        guard page != activePage else { return }
        if page == .notes {
            wasPlayingBeforeNotes = isPlaying
            isPlaying = false
        } else if wasPlayingBeforeNotes {
            isPlaying = true
        }
        activePage = page
    }

    func select(model id: String) {
        focused.select(model: id)
        selectedToken = focused.model.equation.first
    }

    func focus(_ index: Int) {
        guard sessions.indices.contains(index), index != focusedIndex else { return }
        focusedIndex = index
        if let token = selectedToken, !tokens(of: focused.model).contains(token) {
            selectedToken = focused.model.equation.first
        }
    }

    private func tokens(of model: any WaveModel) -> [EquationToken] {
        model.equation + model.energy + model.spectrum
    }

    /// Which pane a horizontal position falls in, and where within it.
    /// `x` and the result are fractions of the stage and pane widths.
    func pane(atStageFraction x: Double, stageWidth: Double) -> (index: Int, x: Double) {
        let count = Double(sessions.count)
        let paneWidth = (stageWidth - Self.paneGap * (count - 1)) / count
        let position = x * stageWidth
        let index = min(sessions.count - 1, max(0, Int(position / (paneWidth + Self.paneGap))))
        let local = (position - Double(index) * (paneWidth + Self.paneGap)) / paneWidth
        return (index, min(1, max(0, local)))
    }
}
