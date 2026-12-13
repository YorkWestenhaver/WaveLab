import AppKit
import MetalKit
import SwiftUI

/// The Metal view all panes of a stage are drawn into, with direct
/// manipulation. Where a drag turns the camera, scroll zooms and right-click
/// disturbs the field; otherwise a click or drag disturbs it.
final class StageMTKView: MTKView {
    var stage: (any AnyStage)?
    private var lastDrag = NSPoint.zero
    private var lastPoke: CFTimeInterval = 0

    override var acceptsFirstResponder: Bool { true }

    private struct Hit {
        let index: Int
        let session: any StageSession
        /// Position inside the pane, origin at its top left.
        let x: Double
        let y: Double
        let aspect: Double
    }

    /// The pane under the pointer, which takes the focus.
    private func locate(_ event: NSEvent) -> Hit? {
        guard let stage, bounds.width > 1, bounds.height > 1 else { return nil }
        let point = convert(event.locationInWindow, from: nil)
        let hit = stage.pane(atStageFraction: point.x / bounds.width, stageWidth: bounds.width)
        stage.focus(hit.index)
        let panes = stage.panes
        let paneWidth = (bounds.width - stagePaneGap * Double(panes.count - 1)) / Double(panes.count)
        return Hit(index: hit.index, session: panes[hit.index], x: hit.x, y: 1 - point.y / bounds.height, aspect: paneWidth / bounds.height)
    }

    private func poke(_ hit: Hit, _ gesture: PokeGesture) {
        stage?.poke(pane: hit.index, x: hit.x, y: hit.y, aspect: hit.aspect, gesture: gesture)
    }

    override func mouseDown(with event: NSEvent) {
        lastDrag = convert(event.locationInWindow, from: nil)
        guard let hit = locate(event), !hit.session.orbitsOnDrag else { return }
        poke(hit, .press)
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let delta = (Float(point.x - lastDrag.x), Float(point.y - lastDrag.y))
        lastDrag = point
        guard let hit = locate(event) else { return }
        if hit.session.orbitsOnDrag {
            hit.session.camera.orbit(dx: delta.0, dy: delta.1)
        } else {
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastPoke > 0.045 {
                poke(hit, .drag)
                lastPoke = now
            }
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        guard let hit = locate(event) else { return }
        poke(hit, .secondary)
    }

    override func scrollWheel(with event: NSEvent) {
        guard let hit = locate(event), hit.session.orbitsOnDrag else { return }
        hit.session.camera.zoom(by: Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.015 : 0.14))
    }
}

struct StageView: NSViewRepresentable {
    let app: AppModel
    let stage: any AnyStage

    final class Coordinator {
        var renderer: StageRenderer?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> StageMTKView {
        let view = StageMTKView(frame: .zero, device: app.context.device)
        view.stage = stage
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.autoResizeDrawable = true
        context.coordinator.renderer = StageRenderer(stage: stage, kit: app.renderKit, recorder: app.recorder, stats: app.stats, view: view)
        view.delegate = context.coordinator.renderer
        return view
    }

    func updateNSView(_ view: StageMTKView, context: Context) {}
}
