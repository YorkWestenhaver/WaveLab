import AppKit
import MetalKit
import SwiftUI
import WaveLabCore

/// The Metal view all panes are drawn into, with direct manipulation:
/// in 1D click or drag the tank to add a pulse; otherwise drag to orbit,
/// scroll to zoom and right-click to add a pulse.
final class StageMTKView: MTKView {
    weak var app: AppModel?
    private var lastDrag = NSPoint.zero
    private var lastPoke: CFTimeInterval = 0

    override var acceptsFirstResponder: Bool { true }

    /// The pane under the pointer, and the pointer's position inside it with
    /// the origin at the top left.
    private func locate(_ event: NSEvent) -> (session: SimulationSession, x: Double, y: Double)? {
        guard let app, bounds.width > 1, bounds.height > 1 else { return nil }
        let point = convert(event.locationInWindow, from: nil)
        let hit = app.pane(atStageFraction: point.x / bounds.width, stageWidth: bounds.width)
        app.focus(hit.index)
        return (app.sessions[hit.index], hit.x, 1 - point.y / bounds.height)
    }

    /// Adds a pulse where the pointer is, allowing for the stretched view.
    private func poke(_ hit: (session: SimulationSession, x: Double, y: Double), strength: Double) {
        guard let app else { return }
        let a = app.physicalView && hit.session.isExpanding ? hit.session.diagnostics.scaleFactor : 1
        hit.session.poke(x: 0.5 + (hit.x - 0.5) / a, y: 0.5 + (hit.y - 0.5) / a, strength: strength)
    }

    override func mouseDown(with event: NSEvent) {
        lastDrag = convert(event.locationInWindow, from: nil)
        guard let hit = locate(event) else { return }
        if hit.session.dimension == 1, hit.y < Double(FieldRenderer.tankSplit) {
            poke(hit, strength: 0.65)
        }
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let delta = (Float(point.x - lastDrag.x), Float(point.y - lastDrag.y))
        lastDrag = point
        guard let hit = locate(event) else { return }
        if hit.session.dimension == 1 {
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastPoke > 0.045, hit.y < Double(FieldRenderer.tankSplit) {
                poke(hit, strength: 0.32)
                lastPoke = now
            }
        } else {
            hit.session.camera.orbit(dx: delta.0, dy: delta.1)
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        guard let hit = locate(event) else { return }
        poke(hit, strength: 0.8)
    }

    override func scrollWheel(with event: NSEvent) {
        guard let hit = locate(event), hit.session.dimension > 1 else { return }
        hit.session.camera.zoom(by: Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.015 : 0.14))
    }
}

struct StageView: NSViewRepresentable {
    let app: AppModel

    final class Coordinator {
        var renderer: FieldRenderer?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> StageMTKView {
        let view = StageMTKView(frame: .zero, device: app.context.device)
        view.app = app
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.autoResizeDrawable = true
        context.coordinator.renderer = FieldRenderer(app: app, view: view)
        view.delegate = context.coordinator.renderer
        return view
    }

    func updateNSView(_ view: StageMTKView, context: Context) {}
}
