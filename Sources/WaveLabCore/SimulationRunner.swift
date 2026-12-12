import Foundation
import Metal
import simd

/// Runs a `Simulation` off the caller's thread without ever blocking it.
///
/// The caller asks for frames with `tick`; the runner commits one command
/// buffer at a time and reads the diagnostics in its completion handler. A
/// tick that arrives while a frame is in flight replaces any tick already
/// waiting, so a heavy lattice runs back to back at its own pace while a light
/// one advances exactly once per tick.
///
/// Complexity per frame: steps × O(N log N) on the GPU, O(N / 256) on the CPU.
public final class SimulationRunner: @unchecked Sendable {
    public struct Frame: Sendable {
        public let diagnostics: DiagnosticsSnapshot
        public let renderState: RenderState
        /// True when this frame advanced time (as opposed to a reset, a
        /// parameter change or a pulse).
        public let advanced: Bool
        /// How many times the simulation had been configured when this frame
        /// was produced. A frame from before the latest `configure` is stale.
        public let generation: Int
        /// Steps taken and simulated time covered by this frame.
        public let steps: Int
        public let timeAdvanced: Double
        /// The stable step on this lattice at this time.
        public let stableTimeStep: Double
    }

    public struct Configuration: Sendable {
        public var model: any WaveModel
        public var parameters: ParameterValues
        public var shape: LatticeShape
        public var seed: UInt32

        public init(model: any WaveModel, parameters: ParameterValues, shape: LatticeShape, seed: UInt32) {
            self.model = model
            self.parameters = parameters
            self.shape = shape
            self.seed = seed
        }
    }

    private let queue = DispatchQueue(label: "wavelab.simulation", qos: .userInteractive)
    private let simulation: Simulation
    private let deliver: @Sendable (Frame) -> Void

    // Confined to `queue`.
    private var inFlight = false
    private var waitingTick: (duration: Double, budget: Double)?
    /// Measured GPU cost of one step on the current lattice.
    private var millisecondsPerStep = 0.0
    private var waitingCommands: [@Sendable () -> Void] = []
    private var generation = 0

    /// `deliver` is called on the main queue, in order.
    public init(context: GPUContext, initial: Configuration, deliver: @escaping @Sendable (Frame) -> Void) throws {
        self.simulation = try Simulation(context: context, model: initial.model, shape: initial.shape)
        self.deliver = deliver
        configure(initial)
    }

    /// Builds a fresh initial condition.
    public func configure(_ configuration: Configuration) {
        submit { [self] in
            do {
                let diagnostics = try simulation.configure(model: configuration.model, parameters: configuration.parameters,
                                                           shape: configuration.shape, seed: configuration.seed)
                millisecondsPerStep = 0
                generation += 1
                publish(diagnostics, advanced: false)
            } catch {
                assertionFailure("Simulation setup failed: \(error.localizedDescription)")
            }
        }
    }

    /// Changes parameters on the running field.
    public func setParameters(_ parameters: ParameterValues) {
        submit { [self] in publish(simulation.setParameters(parameters), advanced: false) }
    }

    public func poke(center: SIMD4<Float>, amplitude: Float, width: Float, phaseKick: Float) {
        submit { [self] in
            publish(simulation.poke(center: center, amplitude: amplitude, width: width, phaseKick: phaseKick), advanced: false)
        }
    }

    /// Asks for one frame that advances by `duration` of simulated time
    /// (negative runs backwards). The frame takes stable steps and is capped
    /// so its GPU time stays near `budgetMilliseconds`; a lattice too heavy
    /// to keep up covers less time per frame instead of stalling the display.
    public func tick(duration: Double, budgetMilliseconds: Double = 24) {
        queue.async { [self] in
            if inFlight {
                waitingTick = (duration, budgetMilliseconds)
            } else {
                startFrame(duration: duration, budget: budgetMilliseconds)
            }
        }
    }

    private func submit(_ command: @escaping @Sendable () -> Void) {
        queue.async { [self] in
            if inFlight {
                waitingCommands.append(command)
            } else {
                command()
            }
        }
    }

    private func startFrame(duration: Double, budget: Double) {
        // Until a frame on this lattice has been timed, take only a few steps.
        let maxSteps = millisecondsPerStep > 0 ? max(1, Int(budget / millisecondsPerStep)) : 4
        guard let frame = simulation.makeFrame(duration: duration, maxSteps: maxSteps) else { return }
        inFlight = true
        let before = simulation.snapshot.time
        let steps = frame.steps
        frame.commands.addCompletedHandler { [self] completed in
            let gpuSeconds = completed.gpuEndTime - completed.gpuStartTime
            queue.async { [self] in
                let diagnostics = simulation.finishFrame(gpuSeconds: gpuSeconds)
                millisecondsPerStep = gpuSeconds * 1000 / Double(steps)
                publish(diagnostics, advanced: true, steps: steps, timeAdvanced: diagnostics.time - before)
                inFlight = false
                let commands = waitingCommands
                waitingCommands.removeAll()
                for command in commands { command() }
                if let next = waitingTick {
                    waitingTick = nil
                    startFrame(duration: next.duration, budget: next.budget)
                }
            }
        }
        frame.commands.commit()
    }

    private func publish(_ diagnostics: DiagnosticsSnapshot, advanced: Bool, steps: Int = 0, timeAdvanced: Double = 0) {
        let frame = Frame(diagnostics: diagnostics, renderState: simulation.renderState, advanced: advanced, generation: generation, steps: steps,
                          timeAdvanced: timeAdvanced, stableTimeStep: simulation.stableTimeStep())
        let deliver = self.deliver
        DispatchQueue.main.async { deliver(frame) }
    }
}
