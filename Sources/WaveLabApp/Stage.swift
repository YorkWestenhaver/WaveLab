import Foundation
import Observation

/// How the pointer asked for a disturbance.
enum PokeGesture {
    case press
    case drag
    case secondary
}

/// One simulation on stage, as the transport, the renderer and the pointer
/// see it. A wave session and a water session both conform.
@MainActor
protocol StageSession: AnyObject {
    var id: UUID { get }
    var dimension: Int { get }
    var camera: OrbitCamera { get set }
    /// Increases on every reset, so views can clear what they accumulated.
    var resetCount: Int { get }
    /// Names how the session is drawn now. When it changes, the renderer
    /// asks for a new drawer.
    var viewKey: String { get }
    /// True when dragging turns the camera; otherwise a drag disturbs the field.
    var orbitsOnDrag: Bool { get }
    var allowsReverse: Bool { get }
    /// Simulated time one display frame covers at normal speed.
    var nominalFrameTime: Double { get }

    func advance(by duration: Double)
    func reset()
}

/// What the stage view and its renderer need of a stage, whatever its sessions are.
@MainActor
protocol AnyStage: AnyObject {
    var panes: [any StageSession] { get }
    func frameTick()
    func focus(_ index: Int)
    /// Which pane a horizontal position falls in, and where within it.
    /// `x` and the result are fractions of the stage and pane widths.
    func pane(atStageFraction x: Double, stageWidth: Double) -> (index: Int, x: Double)
    /// A pointer gesture at a point of a pane, given in [0, 1] from its top left.
    func poke(pane index: Int, x: Double, y: Double, aspect: Double, gesture: PokeGesture)
    func makeDrawer(pane index: Int, kit: RenderKit) -> (any PaneDrawer)?
}

/// The sessions on stage, one or two side by side, under one transport.
/// Each page that simulates has one.
@MainActor
@Observable
final class Stage<Session: StageSession>: AnyStage {
    private(set) var sessions: [Session]
    var focusedIndex = 0

    // Transport, shared by every session on stage.
    var isPlaying = true
    var speed = 1.0
    var isReversed = false

    /// Builds the session a second pane starts with, given the first.
    @ObservationIgnored var makeSecond: (Session) -> Session? = { _ in nil }
    @ObservationIgnored var onPoke: (Session, _ x: Double, _ y: Double, _ aspect: Double, PokeGesture) -> Void = { _, _, _, _, _ in }
    @ObservationIgnored var drawer: (Session, RenderKit) -> (any PaneDrawer)? = { _, _ in nil }
    @ObservationIgnored var onFocus: () -> Void = {}

    init(first: Session) {
        sessions = [first]
    }

    var focused: Session { sessions[min(focusedIndex, sessions.count - 1)] }
    var isComparing: Bool { sessions.count > 1 }
    var panes: [any StageSession] { sessions }

    /// Called once per display frame.
    func frameTick() {
        guard isPlaying else { return }
        for session in sessions {
            session.advance(by: session.nominalFrameTime * speed * direction(session))
        }
    }

    /// Pauses and advances one frame's worth.
    func stepOnce() {
        isPlaying = false
        for session in sessions {
            session.advance(by: session.nominalFrameTime * direction(session))
        }
    }

    private func direction(_ session: Session) -> Double { isReversed && session.allowsReverse ? -1 : 1 }

    func resetAll() {
        for session in sessions { session.reset() }
    }

    /// Opens or closes the second pane.
    func toggleCompare() {
        if isComparing {
            sessions = [focused]
            focusedIndex = 0
        } else if let second = makeSecond(focused) {
            open(second: second)
        }
    }

    /// Puts `second` beside the focused session and restarts the first, so
    /// both run from the same clock.
    func open(second: Session) {
        let first = focused
        second.camera = first.camera
        sessions = [first, second]
        first.reset()
        focusedIndex = 1
        onFocus()
    }

    func focus(_ index: Int) {
        guard sessions.indices.contains(index), index != focusedIndex else { return }
        focusedIndex = index
        onFocus()
    }

    func pane(atStageFraction x: Double, stageWidth: Double) -> (index: Int, x: Double) {
        let count = Double(sessions.count)
        let paneWidth = (stageWidth - stagePaneGap * (count - 1)) / count
        let position = x * stageWidth
        let index = min(sessions.count - 1, max(0, Int(position / (paneWidth + stagePaneGap))))
        let local = (position - Double(index) * (paneWidth + stagePaneGap)) / paneWidth
        return (index, min(1, max(0, local)))
    }

    func poke(pane index: Int, x: Double, y: Double, aspect: Double, gesture: PokeGesture) {
        guard sessions.indices.contains(index) else { return }
        onPoke(sessions[index], x, y, aspect, gesture)
    }

    func makeDrawer(pane index: Int, kit: RenderKit) -> (any PaneDrawer)? {
        sessions.indices.contains(index) ? drawer(sessions[index], kit) : nil
    }
}

/// Gap between panes when comparing, in points. The stage, the renderer and
/// the overlays all lay out from it.
let stagePaneGap = 10.0

/// What the renderer measures about itself.
@MainActor
@Observable
final class RenderStats {
    var framesPerSecond = 60.0
    var renderMilliseconds = 0.0
}
