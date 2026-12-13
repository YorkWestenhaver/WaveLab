import Foundation
import Metal
import simd

/// Runs a solver off the caller's thread without ever blocking it.
///
/// The caller asks for frames with `tick`; the runner commits one command
/// buffer at a time and reads the diagnostics in its completion handler. A
/// tick that arrives while a frame is in flight replaces any tick already
/// waiting, so a heavy lattice runs back to back at its own pace while a light
/// one advances exactly once per tick.
///
/// Complexity per frame: the solver's cost per step times the steps taken, on
/// the GPU; the CPU only reads the reduced diagnostics.
public final class Runner<S: Solver>: @unchecked Sendable {
    public typealias Configuration = S.Configuration

    public struct Frame: Sendable {
        public let diagnostics: S.Diagnostics
        public let renderState: S.RenderState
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

    private let queue = DispatchQueue(label: "wavelab.simulation", qos: .userInteractive)
    private let solver: S
    private let deliver: @Sendable (Frame) -> Void

    // Confined to `queue`.
    private var inFlight = false
    private var waitingTick: (duration: Double, budget: Double)?
    /// Measured GPU cost of one step on the current lattice.
    private var millisecondsPerStep = 0.0
    private var waitingCommands: [@Sendable () -> Void] = []
    private var generation = 0

    /// `deliver` is called on the main queue, in order.
    public init(solver: S, initial: Configuration, deliver: @escaping @Sendable (Frame) -> Void) {
        self.solver = solver
        self.deliver = deliver
        configure(initial)
    }

    /// Builds a fresh initial condition.
    public func configure(_ configuration: Configuration) {
        submit { [self] in
            do {
                let diagnostics = try solver.configure(configuration)
                millisecondsPerStep = 0
                generation += 1
                publish(diagnostics, advanced: false)
            } catch {
                assertionFailure("Solver setup failed: \(error.localizedDescription)")
            }
        }
    }

    /// Changes parameters on the running field.
    public func setParameters(_ parameters: ParameterValues) {
        submit { [self] in publish(solver.setParameters(parameters), advanced: false) }
    }

    public func disturb(_ disturbance: S.Disturbance) {
        submit { [self] in publish(solver.disturb(disturbance), advanced: false) }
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
        let before = solver.time
        guard let frame = solver.makeFrame(duration: duration, maxSteps: maxSteps) else { return }
        inFlight = true
        let steps = frame.steps
        frame.commands.addCompletedHandler { [self] completed in
            let gpuSeconds = completed.gpuEndTime - completed.gpuStartTime
            queue.async { [self] in
                let diagnostics = solver.finishFrame(gpuSeconds: gpuSeconds)
                millisecondsPerStep = gpuSeconds * 1000 / Double(steps)
                publish(diagnostics, advanced: true, steps: steps, timeAdvanced: solver.time - before)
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

    private func publish(_ diagnostics: S.Diagnostics, advanced: Bool, steps: Int = 0, timeAdvanced: Double = 0) {
        let frame = Frame(diagnostics: diagnostics, renderState: solver.renderState, advanced: advanced, generation: generation, steps: steps,
                          timeAdvanced: timeAdvanced, stableTimeStep: solver.stableStep)
        let deliver = self.deliver
        DispatchQueue.main.async { deliver(frame) }
    }
}

/// The runner of the wave models.
public typealias SimulationRunner = Runner<Simulation>

public extension Runner where S == Simulation {
    convenience init(context: GPUContext, initial: Configuration, deliver: @escaping @Sendable (Frame) -> Void) throws {
        self.init(solver: try Simulation(context: context, model: initial.model, shape: initial.shape), initial: initial, deliver: deliver)
    }

    func poke(center: SIMD4<Float>, amplitude: Float, width: Float, phaseKick: Float) {
        disturb(Simulation.Pulse(center: center, amplitude: amplitude, width: width, phaseKick: phaseKick))
    }
}
