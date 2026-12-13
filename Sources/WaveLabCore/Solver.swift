import Foundation
import Metal

/// Something a `Runner` can drive: it builds an initial state, encodes frames
/// of time steps into command buffers and reads back what each frame measured.
///
/// A solver is not thread-safe. The runner confines it to one queue.
public protocol Solver: AnyObject, SendableMetatype {
    /// What to simulate: everything needed to build an initial state.
    associatedtype Configuration: Sendable
    /// What a frame measured.
    associatedtype Diagnostics: Sendable
    /// The buffers a renderer needs to draw the current state.
    associatedtype RenderState: Sendable
    /// Something added to the running state from outside, such as a pulse.
    associatedtype Disturbance: Sendable

    var time: Double { get }
    var renderState: RenderState { get }
    /// The largest step the scheme takes safely in the current state.
    /// Infinite when any step length is exact.
    var stableStep: Double { get }

    /// Builds a fresh initial state and measures it.
    func configure(_ configuration: Configuration) throws -> Diagnostics
    /// Changes parameters without touching the state.
    func setParameters(_ parameters: ParameterValues) -> Diagnostics
    func disturb(_ disturbance: Disturbance) -> Diagnostics

    /// Encodes the fewest stable steps that cover `duration`, at most
    /// `maxSteps`, followed by the diagnostics. Returns nil when the solver
    /// cannot advance. Commit the buffer, then call `finishFrame` with its
    /// GPU time once it has completed.
    func makeFrame(duration: Double, maxSteps: Int) -> (commands: MTLCommandBuffer, steps: Int)?
    func finishFrame(gpuSeconds: Double) -> Diagnostics
}

/// How many steps of what length cover `duration` without exceeding the
/// stable step or `maxSteps`. When the cap bites, the frame takes full stable
/// steps and covers less time.
func frameSteps(duration: Double, stable: Double, maxSteps: Int) -> (steps: Int, dt: Double) {
    let needed = (abs(duration) / stable).rounded(.up)
    let steps = Int(min(max(needed, 1), Double(maxSteps)))
    let dt = needed <= Double(maxSteps) ? duration / Double(steps) : (duration < 0 ? -stable : stable)
    return (steps, dt)
}
