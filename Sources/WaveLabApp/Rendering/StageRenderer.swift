import Foundation
import Metal
import MetalKit
import simd

/// Draws every pane of a stage into one view, side by side, and hands each
/// finished frame to the recorder. It knows nothing about what a pane shows:
/// each session's drawer does the drawing.
///
/// Drawing never waits on the GPU. The simulations and the renderer share one
/// command queue, so a frame always sees a state between two steps.
@MainActor
final class StageRenderer: NSObject, MTKViewDelegate {
    private let stage: any AnyStage
    private let kit: RenderKit
    private let recorder: FrameRecorder
    private let stats: RenderStats

    private var drawers: [UUID: (key: String, drawer: any PaneDrawer)] = [:]
    private var frameStamp = CFAbsoluteTimeGetCurrent()
    private var framesSinceStamp = 0

    init(stage: any AnyStage, kit: RenderKit, recorder: FrameRecorder, stats: RenderStats, view: MTKView) {
        self.stage = stage
        self.kit = kit
        self.recorder = recorder
        self.stats = stats
        view.device = kit.device
        view.colorPixelFormat = RenderKit.colorFormat
        view.depthStencilPixelFormat = RenderKit.depthFormat
        view.clearColor = MTLClearColor(red: 0.022, green: 0.042, blue: 0.084, alpha: 1)
        view.preferredFramesPerSecond = 60
        // The recorder copies out of the drawable.
        view.framebufferOnly = false
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        stage.frameTick()
        measureFrameRate()

        let panes = stage.panes
        drawers = drawers.filter { id, _ in panes.contains { $0.id == id } }
        for (index, pane) in panes.enumerated() where drawers[pane.id]?.key != pane.viewKey {
            drawers[pane.id] = stage.makeDrawer(pane: index, kit: kit).map { (pane.viewKey, $0) }
        }

        guard let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commands = kit.queue.makeCommandBuffer() else { return }

        // Compute passes first.
        var advanced = false
        for pane in panes {
            if drawers[pane.id]?.drawer.prepare(commands: commands) == true { advanced = true }
        }

        if let encoder = commands.makeRenderCommandEncoder(descriptor: pass) {
            let size = view.drawableSize
            let scale = size.width / max(view.bounds.width, 1)
            let gap = stagePaneGap * scale
            let paneWidth = (size.width - gap * Double(panes.count - 1)) / Double(panes.count)
            for (index, pane) in panes.enumerated() {
                guard let drawer = drawers[pane.id]?.drawer, paneWidth >= 1 else { continue }
                let x = Double(index) * (paneWidth + gap)
                encoder.setViewport(MTLViewport(originX: x, originY: 0, width: paneWidth, height: size.height, znear: 0, zfar: 1))
                let left = Int(x.rounded())
                encoder.setScissorRect(MTLScissorRect(x: left, y: 0, width: max(1, min(Int(paneWidth.rounded()), Int(size.width) - left)), height: Int(size.height)))
                drawer.draw(encoder, viewport: SIMD2<Float>(Float(paneWidth), Float(size.height)))
            }
            encoder.endEncoding()
        }

        recorder.capture(drawable.texture, commands: commands, advanced: advanced)

        commands.addCompletedHandler { [weak stats] completed in
            let milliseconds = (completed.gpuEndTime - completed.gpuStartTime) * 1000
            Task { @MainActor in
                guard let stats else { return }
                stats.renderMilliseconds += 0.1 * (milliseconds - stats.renderMilliseconds)
            }
        }
        commands.present(drawable)
        commands.commit()
    }

    private func measureFrameRate() {
        framesSinceStamp += 1
        let now = CFAbsoluteTimeGetCurrent()
        if now - frameStamp >= 0.5 {
            stats.framesPerSecond = Double(framesSinceStamp) / (now - frameStamp)
            framesSinceStamp = 0
            frameStamp = now
        }
    }
}
