import Foundation
import Observation
import simd
import WaveLabCore

/// One sample of a water method's series, for the charts.
struct SeriesSample: Sendable {
    let time: Double
    let values: [Double]
}

/// One water simulation and everything the interface shows about it: which
/// method and scenario it runs, on what grid, its parameters and its latest
/// measurements. The Water page shows one session, or two side by side.
@MainActor
@Observable
final class WaterSession: Identifiable, StageSession {
    nonisolated let id = UUID()
    let registry: WaterRegistry

    private(set) var method: any WaterMethod
    private(set) var dimension: Int
    private(set) var resolution: Int
    private(set) var scenario: WaterScenario
    private(set) var parameters: ParameterValues
    private(set) var diagnostics = WaterDiagnostics()
    private(set) var history: [SeriesSample] = []
    /// Simulated time covered per frame over the time asked for. Below one
    /// when the state is too heavy to keep up with the display.
    private(set) var pace = 1.0
    private(set) var resetCount = 0
    /// How the latest picture is to be drawn. Nil until the first frame arrives.
    private(set) var view: WaterView?

    var camera = OrbitCamera()

    @ObservationIgnored private(set) var renderState: WaterRenderState?
    @ObservationIgnored private var runner: Runner<WaterSimulation>!
    @ObservationIgnored private var lastRequest = 0.0
    @ObservationIgnored private var frameCount = 0
    /// Number of initial states asked for, the first one in `init`.
    @ObservationIgnored private var generation = 1
    @ObservationIgnored private var lastDisturbance: (position: SIMD2<Float>, time: CFAbsoluteTime)?

    private static let historyLimit = 240

    init(context: GPUContext, registry: WaterRegistry, methodID: String? = nil, dimension requested: Int? = nil, resolution: Int? = nil,
         scenarioID: String? = nil) throws {
        self.registry = registry
        let method = methodID.flatMap(registry.method(id:)) ?? registry.methods[0]
        let dimension = requested.flatMap { method.supportedDimensions.contains($0) ? $0 : nil } ?? method.supportedDimensions[0]
        let preset = scenarioID.flatMap(method.preset(id:)) ?? method.presets[0]
        var parameters = ParameterValues(defaultsOf: method)
        parameters.apply(preset.values)
        self.method = method
        self.dimension = dimension
        self.resolution = resolution.flatMap { method.resolutions(dimension: dimension).contains($0) ? $0 : nil } ?? method.defaultResolution(dimension: dimension)
        self.scenario = WaterScenario(id: preset.id)!
        self.parameters = parameters
        self.runner = Runner(solver: try WaterSimulation(context: context, method: method), initial: configuration) { [weak self] frame in
            MainActor.assumeIsolated { self?.receive(frame) }
        }
    }

    var shape: LatticeShape { method.lattice(dimension: dimension, resolution: resolution, parameters) }
    var preset: ModelPreset? { method.preset(id: scenario.id) }

    /// How the current picture is drawn and handled. Nil until the first frame arrives.
    var viewHandler: WaterViewHandler? { view.flatMap { waterViews[$0] } }
    var viewKey: String { "water.\(method.id).\(dimension).\(renderState?.picture.view.key ?? "")" }
    var orbitsOnDrag: Bool { viewHandler?.orbitsOnDrag ?? true }
    var resolutionLabel: String {
        method.resolutionLabel(resolution, dimension: dimension) ?? gridLabel(resolution: resolution, dimension: dimension)
    }
    var allowsReverse: Bool { method.isReversible }
    var nominalFrameTime: Double { method.frameTime(parameters) }

    private var configuration: WaterSimulation.Configuration {
        .init(method: method, parameters: parameters, shape: shape, scenario: scenario)
    }

    // MARK: - Choices

    /// Switches method, keeping the scenario when the new method supports it.
    func select(method id: String) {
        guard let next = registry.method(id: id), next.id != method.id else { return }
        method = next
        dimension = next.supportedDimensions[0]
        resolution = next.defaultResolution(dimension: dimension)
        parameters = ParameterValues(defaultsOf: next)
        apply(preset: next.preset(id: scenario.id) ?? next.presets[0])
    }

    func select(dimension next: Int) {
        guard method.supportedDimensions.contains(next), next != dimension else { return }
        dimension = next
        resolution = method.defaultResolution(dimension: next)
        reset()
    }

    func select(resolution next: Int) {
        guard method.resolutions(dimension: dimension).contains(next), next != resolution else { return }
        resolution = next
        reset()
    }

    func apply(preset: ModelPreset) {
        guard let next = WaterScenario(id: preset.id) else { return }
        scenario = next
        parameters.apply(preset.values)
        reset()
    }

    func set(parameter: ParameterDescriptor, to value: Double) {
        parameters[parameter.id] = value
        if parameter.requiresReset {
            reset()
        } else {
            runner.setParameters(parameters)
        }
    }

    func reset() {
        history.removeAll()
        frameCount = 0
        pace = 1
        resetCount += 1
        generation += 1
        runner.configure(configuration)
    }

    // MARK: - Time

    func advance(by duration: Double) {
        guard !diagnostics.failed else { return }
        lastRequest = duration
        runner.tick(duration: duration)
    }

    /// Drops something into the water at a point of the box, given in
    /// metres from its centre.
    func disturb(at position: SIMD2<Float>, strength: Double) {
        // Two disturbances in quick succession are a drag: pass on how fast the pointer moved.
        let now = CFAbsoluteTimeGetCurrent()
        var velocity = SIMD2<Float>.zero
        if let last = lastDisturbance, now - last.time < 0.25 {
            velocity = (position - last.position) / Float(max(now - last.time, 1e-3))
        }
        lastDisturbance = (position, now)
        runner.disturb(WaterDisturbance(position: position, radius: 0.02 * shape.lengths[0], strength: Float(strength), velocity: velocity))
    }

    private func receive(_ frame: Runner<WaterSimulation>.Frame) {
        // Frames still in flight when a reset was asked for belong to the old state.
        guard frame.generation == generation else { return }
        diagnostics = frame.diagnostics
        renderState = frame.renderState
        if view != frame.renderState.picture.view { view = frame.renderState.picture.view }
        if frame.advanced, lastRequest != 0 {
            pace += 0.2 * (min(1, abs(frame.timeAdvanced / lastRequest)) - pace)
        }
        frameCount += 1
        // Charts sample every other frame; that is still 30 Hz.
        if history.isEmpty || !frame.advanced || frameCount % 2 == 0 {
            history.append(SeriesSample(time: diagnostics.time, values: diagnostics.measurement.values))
            if history.count > Self.historyLimit { history.removeFirst(history.count - Self.historyLimit) }
        }
    }
}
