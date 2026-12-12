import Foundation
import Observation
import simd
import WaveLabCore

struct EnergySample: Sendable {
    let time: Double
    let kinetic: Double
    let potential: Double
    let total: Double
}

/// Orbit camera for the 2D surface and the 3D volume.
struct OrbitCamera {
    var yaw: Float = 0.62
    var pitch: Float = 0.56
    var distance: Float = 5.4

    mutating func orbit(dx: Float, dy: Float) {
        yaw -= dx * 0.0085
        pitch = max(-1.32, min(1.32, pitch - dy * 0.0085))
    }

    mutating func zoom(by delta: Float) {
        distance = max(2.2, min(11.5, distance - delta))
    }
}

/// One simulation and everything the interface shows about it: which model,
/// preset, dimension and grid it runs, its parameters, and its latest
/// diagnostics. The app shows one session, or two side by side.
@MainActor
@Observable
final class SimulationSession: Identifiable {
    nonisolated let id = UUID()
    let registry: ModelRegistry

    private(set) var model: any WaveModel
    private(set) var dimension: Int
    private(set) var resolution: Int
    private(set) var presetID: String
    private(set) var parameters: ParameterValues
    private(set) var diagnostics = DiagnosticsSnapshot()
    private(set) var history: [EnergySample] = []
    private(set) var stableTimeStep = 0.0
    /// Simulated time covered per frame over the time asked for. Below one
    /// when the lattice is too heavy to keep up with the display.
    private(set) var pace = 1.0
    /// Increases on every reset, so views can clear what they accumulated.
    private(set) var resetCount = 0

    var camera = OrbitCamera()
    /// Position of the displayed 3D slice along the fourth axis, in [0, 1).
    var wSlice = 0.5

    @ObservationIgnored private(set) var renderState: RenderState?
    @ObservationIgnored private var runner: SimulationRunner!
    @ObservationIgnored private var seed: UInt32
    @ObservationIgnored private var lastRequest = 0.0
    @ObservationIgnored private var frameCount = 0
    /// Number of initial conditions asked for, the first one in `init`.
    @ObservationIgnored private var generation = 1

    private static let historyLimit = 240

    init(context: GPUContext, registry: ModelRegistry, modelID: String? = nil, dimension: Int? = nil,
         resolution: Int? = nil, presetID: String? = nil) throws {
        self.registry = registry
        let model = modelID.flatMap(registry.model(id:)) ?? registry.models[0]
        let dimension = dimension.flatMap { model.supportedDimensions.contains($0) ? $0 : nil } ?? model.supportedDimensions[0]
        let preset = presetID.flatMap(model.preset(id:)) ?? model.presets[0]
        var parameters = ParameterValues(defaultsOf: model)
        parameters.apply(preset.values)
        self.model = model
        self.dimension = dimension
        self.resolution = resolution.flatMap { LatticeShape.resolutions(dimension: dimension).contains($0) ? $0 : nil }
            ?? LatticeShape.defaultResolution(dimension: dimension)
        self.presetID = preset.id
        self.seed = preset.seed
        self.parameters = model.adjusted(parameters, dimension: dimension)
        self.runner = try SimulationRunner(context: context, initial: configuration) { [weak self] frame in
            MainActor.assumeIsolated { self?.receive(frame) }
        }
    }

    var shape: LatticeShape { .standard(dimension: dimension, resolution: resolution) }
    var preset: ModelPreset? { model.preset(id: presetID) }
    var isExpanding: Bool { !model.scaleFactor(parameters).isStatic }

    private var configuration: SimulationRunner.Configuration {
        .init(model: model, parameters: parameters, shape: shape, seed: seed)
    }

    /// Simulated time one display frame covers at normal speed.
    var nominalFrameTime: Double {
        switch dimension {
        case 1: return 0.018
        case 2: return 0.012
        default: return 0.007
        }
    }

    // MARK: - Choices

    func select(model id: String) {
        guard let next = registry.model(id: id), next.id != model.id else { return }
        model = next
        if !next.supportedDimensions.contains(dimension) {
            dimension = next.supportedDimensions[0]
            resolution = LatticeShape.defaultResolution(dimension: dimension)
        }
        parameters = ParameterValues(defaultsOf: next)
        apply(preset: next.presets[0])
    }

    func select(dimension next: Int) {
        guard model.supportedDimensions.contains(next), next != dimension else { return }
        dimension = next
        resolution = LatticeShape.defaultResolution(dimension: next)
        parameters = model.adjusted(parameters, dimension: next)
        reset()
    }

    func select(resolution next: Int) {
        guard LatticeShape.resolutions(dimension: dimension).contains(next), next != resolution else { return }
        resolution = next
        reset()
    }

    func apply(preset: ModelPreset) {
        presetID = preset.id
        seed = preset.seed
        parameters.apply(preset.values)
        parameters = model.adjusted(parameters, dimension: dimension)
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

    /// Asks the simulation to cover `duration` of simulated time.
    func advance(by duration: Double) {
        guard !diagnostics.collapsed else { return }
        lastRequest = duration
        runner.tick(duration: duration)
    }

    /// Adds a pulse at a point of the view, given in [0, 1] across the box.
    func poke(x: Double, y: Double = 0.5, strength: Double = 0.65) {
        let lengths = shape.lengths
        let amplitude = max(model.referenceAmplitude(parameters), 0.5) * strength
        var centre = SIMD4<Float>(repeating: 0)
        centre.x = Float(x - 0.5) * lengths[0]
        if dimension > 1 { centre.y = Float(y - 0.5) * lengths[1] }
        if dimension > 3 { centre.w = Float(wSlice - 0.5) * lengths[3] }
        runner.poke(center: centre, amplitude: Float(amplitude), width: lengths[0] * (dimension == 1 ? 0.045 : 0.11), phaseKick: 0.15)
    }

    private func receive(_ frame: SimulationRunner.Frame) {
        // Frames still in flight when a reset was asked for belong to the old field.
        guard frame.generation == generation else { return }
        diagnostics = frame.diagnostics
        renderState = frame.renderState
        stableTimeStep = frame.stableTimeStep
        if frame.advanced, lastRequest != 0 {
            pace += 0.2 * (min(1, abs(frame.timeAdvanced / lastRequest)) - pace)
        }
        frameCount += 1
        // Charts sample every other frame; that is still 30 Hz.
        if history.isEmpty || !frame.advanced || frameCount % 2 == 0 {
            history.append(EnergySample(time: diagnostics.time, kinetic: diagnostics.kineticEnergy,
                                        potential: diagnostics.potentialEnergy, total: diagnostics.hamiltonian))
            if history.count > Self.historyLimit { history.removeFirst(history.count - Self.historyLimit) }
        }
    }
}
