import Foundation
import Observation
import WaveLabCore

/// Top-level pages inside WaveLab.
enum AppPage: String, CaseIterable, Identifiable {
    case simulation = "Simulation"
    case water = "Water"
    case notes = "Notes"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .simulation: return "waveform.path.ecg"
        case .water: return "water.waves"
        case .notes: return "function"
        }
    }
}

/// Application state: one stage per simulating page, the view options and
/// the recorder.
@MainActor
@Observable
final class AppModel {
    let context: GPUContext
    let registry = ModelRegistry.standard
    let waterRegistry = WaterRegistry.standard
    let recorder = FrameRecorder()
    let notesSettings = NotesSettings()
    let stats = RenderStats()
    @ObservationIgnored private(set) lazy var renderKit = RenderKit(context: context)

    /// The wave models of the Simulation page.
    let waves: Stage<SimulationSession>
    /// The methods of the Water page.
    let water: Stage<WaterSession>
    var activePage: AppPage

    // Wave view options.
    /// Draw expanding models in physical coordinates: space stretched by a(t).
    var physicalView = true
    var showPhase = true
    var showRealPart = false
    var showEnergyDensities = true
    var showThresholds = true
    var selectedToken: EquationToken?

    // Water view options.
    /// Colour the water by a measured quantity in place of the lit surface.
    var waterDataView = false
    /// Heights are drawn this many times taller than lengths.
    var waterVerticalScale = 2.0
    var waterToken: EquationToken?

    init() {
        // Launch arguments choose the starting point, e.g.
        //   -model jeans_gravity -dimension 3 -grid 128 -preset cosmic_web -compare expanding_web
        //   -page water -method linear_ocean -scenario drop -grid 512 -compare wave_group -data YES
        //   -page water -method shallow_water -scenario dam_break -compare dam_break -compareMethod particles
        let arguments = UserDefaults.standard
        func number(_ key: String) -> Int? { arguments.integer(forKey: key) > 0 ? arguments.integer(forKey: key) : nil }
        let page = arguments.string(forKey: "page").flatMap { name in AppPage.allCases.first { $0.rawValue.lowercased() == name.lowercased() } } ?? .simulation
        do {
            let context = try GPUContext()
            self.context = context
            activePage = page
            waves = Stage(first: try SimulationSession(context: context, registry: registry, modelID: arguments.string(forKey: "model"),
                                                       dimension: number("dimension"), resolution: page == .simulation ? number("grid") : nil,
                                                       presetID: arguments.string(forKey: "preset")))
            water = Stage(first: try WaterSession(context: context, registry: waterRegistry, methodID: arguments.string(forKey: "method"),
                                                  dimension: page == .water ? number("dimension") : nil,
                                                  resolution: page == .water ? number("grid") : nil, scenarioID: arguments.string(forKey: "scenario")))
        } catch {
            fatalError("WaveLab needs a Metal GPU: \(error.localizedDescription)")
        }
        waterDataView = arguments.bool(forKey: "data")
        selectedToken = waves.focused.model.equation.first
        waterToken = water.focused.method.equation.first
        connectWaves()
        connectWater()

        if let other = arguments.string(forKey: "compare") {
            if page == .water {
                if let second = waterSession(like: water.focused, methodID: arguments.string(forKey: "compareMethod"), scenarioID: other) {
                    water.open(second: second)
                }
            } else if let second = waveSession(like: waves.focused, presetID: other) {
                waves.open(second: second)
            }
        }
    }

    func select(page: AppPage) {
        activePage = page
    }

    // MARK: - Waves

    var highlight: HighlightTarget { selectedToken?.highlight ?? .none }

    func select(model id: String) {
        waves.focused.select(model: id)
        selectedToken = waves.focused.model.equation.first
    }

    private func waveSession(like first: SimulationSession, presetID: String) -> SimulationSession? {
        try? SimulationSession(context: context, registry: registry, modelID: first.model.id, dimension: first.dimension,
                               resolution: first.resolution, presetID: presetID)
    }

    private func connectWaves() {
        // The second pane starts as the focused session's model, dimension
        // and grid with the next preset in the list.
        waves.makeSecond = { [unowned self] first in
            let presets = first.model.presets
            let current = presets.firstIndex { $0.id == first.presetID } ?? 0
            return waveSession(like: first, presetID: presets[(current + 1) % presets.count].id)
        }
        waves.onFocus = { [unowned self] in
            if let token = selectedToken, !waves.focused.model.tokens.contains(token) {
                selectedToken = waves.focused.model.equation.first
            }
        }
        waves.drawer = { [unowned self] session, kit in makeWaveDrawer(session: session, app: self, kit: kit) }
        waves.onPoke = { [unowned self] session, x, y, _, gesture in
            let strength: Double
            switch gesture {
            case .press, .drag:
                // In one dimension only the tank takes pulses, not the waterfall under it.
                guard y < Double(TankDrawer.split) else { return }
                strength = gesture == .press ? 0.65 : 0.32
            case .secondary:
                strength = 0.8
            }
            // Allow for the stretched view of an expanding box.
            let a = physicalView && session.isExpanding ? session.diagnostics.scaleFactor : 1
            session.poke(x: 0.5 + (x - 0.5) / a, y: 0.5 + (y - 0.5) / a, strength: strength)
        }
    }

    // MARK: - Water

    func select(method id: String) {
        water.focused.select(method: id)
        waterToken = water.focused.method.equation.first
    }

    private func waterSession(like first: WaterSession, methodID: String? = nil, scenarioID: String) -> WaterSession? {
        try? WaterSession(context: context, registry: waterRegistry, methodID: methodID ?? first.method.id,
                          dimension: first.dimension, resolution: methodID == nil ? first.resolution : nil, scenarioID: scenarioID)
    }

    private func connectWater() {
        // The second pane runs the same scenario in the next method that
        // supports it. With no such method it runs this method's next scenario.
        water.makeSecond = { [unowned self] first in
            let methods = waterRegistry.methods
            let current = methods.firstIndex { $0.id == first.method.id } ?? 0
            let others = (1..<methods.count).map { methods[(current + $0) % methods.count] }
            if let other = others.first(where: { $0.scenarios.contains(first.scenario) }) {
                return waterSession(like: first, methodID: other.id, scenarioID: first.scenario.id)
            }
            let presets = first.method.presets
            let index = presets.firstIndex { $0.id == first.scenario.id } ?? 0
            return waterSession(like: first, scenarioID: presets[(index + 1) % presets.count].id)
        }
        water.onFocus = { [unowned self] in
            if let token = waterToken, !water.focused.method.tokens.contains(token) {
                waterToken = water.focused.method.equation.first
            }
        }
        water.drawer = { [unowned self] session, kit in session.viewHandler?.makeDrawer(session, self, kit) }
        water.onPoke = { session, x, y, aspect, gesture in
            // Where a drag turns the camera, only a right-click reaches the water.
            guard let handler = session.viewHandler, gesture == .secondary || !handler.orbitsOnDrag,
                  let point = handler.boxPoint(session, x, y, aspect) else { return }
            session.disturb(at: point, strength: gesture == .drag ? 0.5 : 1)
        }
    }
}
