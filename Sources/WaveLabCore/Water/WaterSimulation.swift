import Foundation
import Metal

/// One water method on one lattice: the clock, the frame pacing and the
/// baseline around a `WaterSolver`, so a `Runner` can drive any method.
///
/// Not thread-safe. Tests drive it directly; the app drives it through a
/// `Runner`, which confines it to one queue.
public final class WaterSimulation: Solver {
    public struct Configuration: Sendable {
        public var method: any WaterMethod
        public var parameters: ParameterValues
        public var shape: LatticeShape
        public var scenario: WaterScenario

        public init(method: any WaterMethod, parameters: ParameterValues, shape: LatticeShape, scenario: WaterScenario) {
            self.method = method
            self.parameters = parameters
            self.shape = shape
            self.scenario = scenario
        }
    }

    public let context: GPUContext
    public private(set) var method: any WaterMethod
    public private(set) var shape: LatticeShape
    public private(set) var time: Double = 0
    public private(set) var stepCount = 0
    public private(set) var snapshot = WaterDiagnostics()

    private var solver: any WaterSolver
    private var revision: UInt64 = 0
    private var initialValues: [Double] = []

    /// Builds the method's solver. Nothing is simulated until `configure`.
    public init(context: GPUContext, method: any WaterMethod) throws {
        self.context = context
        self.method = method
        let dimension = method.supportedDimensions[0]
        self.shape = method.lattice(dimension: dimension, resolution: method.defaultResolution(dimension: dimension),
                                    ParameterValues(defaultsOf: method))
        self.solver = try method.makeSolver(context: context)
    }

    public var renderState: WaterRenderState {
        WaterRenderState(shape: shape, picture: solver.picture, revision: revision)
    }

    public var stableStep: Double { solver.stableStep }

    @discardableResult
    public func configure(_ configuration: Configuration) throws -> WaterDiagnostics {
        precondition(configuration.method.supportedDimensions.contains(configuration.shape.rank),
                     "\(configuration.method.id) does not support rank \(configuration.shape.rank)")
        if configuration.method.id != method.id {
            solver = try configuration.method.makeSolver(context: context)
            method = configuration.method
        }
        shape = configuration.shape
        try solver.configure(parameters: configuration.parameters, shape: shape, scenario: configuration.scenario)
        time = 0
        stepCount = 0
        return measure { _ in }
    }

    @discardableResult
    public func setParameters(_ parameters: ParameterValues) -> WaterDiagnostics {
        solver.setParameters(parameters)
        return measure { _ in }
    }

    @discardableResult
    public func disturb(_ disturbance: WaterDisturbance) -> WaterDiagnostics {
        measure { solver.encodeDisturbance(disturbance, commands: $0) }
    }

    /// Runs `encode`, measures the state and takes the result as the new
    /// baseline: whatever just happened came from outside the dynamics.
    private func measure(after encode: (MTLCommandBuffer) -> Void) -> WaterDiagnostics {
        let commands = context.queue.makeCommandBuffer()!
        encode(commands)
        solver.encodeMeasurement(commands: commands)
        commands.commit()
        commands.waitUntilCompleted()
        revision &+= 1
        return finish(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime, rebaseline: true)
    }

    public func makeFrame(duration: Double, maxSteps: Int) -> (commands: MTLCommandBuffer, steps: Int)? {
        guard duration != 0, maxSteps > 0, !snapshot.failed, duration > 0 || method.isReversible else { return nil }
        let (steps, dt) = frameSteps(duration: duration, stable: solver.stableStep, maxSteps: maxSteps)
        let commands = context.queue.makeCommandBuffer()!
        solver.encodeSteps(steps, dt: dt, commands: commands)
        solver.encodeMeasurement(commands: commands)
        time += Double(steps) * dt
        stepCount += steps
        revision &+= 1
        return (commands, steps)
    }

    @discardableResult
    public func finishFrame(gpuSeconds: Double) -> WaterDiagnostics {
        finish(gpuSeconds: gpuSeconds, rebaseline: false)
    }

    private func finish(gpuSeconds: Double, rebaseline: Bool) -> WaterDiagnostics {
        var s = WaterDiagnostics()
        s.time = time
        s.stepCount = stepCount
        s.gpuMilliseconds = max(0, gpuSeconds) * 1000
        s.measurement = solver.readMeasurement()
        if rebaseline { initialValues = s.measurement.values }
        s.initialValues = initialValues
        snapshot = s
        return s
    }

    /// Advances by `duration` in stable steps and waits for the result.
    @discardableResult
    public func advance(by duration: Double) -> WaterDiagnostics {
        var remaining = duration
        while abs(remaining) > 1e-12 {
            let before = time
            guard let frame = makeFrame(duration: remaining, maxSteps: 256) else { break }
            frame.commands.commit()
            frame.commands.waitUntilCompleted()
            finishFrame(gpuSeconds: frame.commands.gpuEndTime - frame.commands.gpuStartTime)
            remaining -= time - before
        }
        return snapshot
    }
}
