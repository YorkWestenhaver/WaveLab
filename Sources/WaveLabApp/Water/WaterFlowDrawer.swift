import Foundation
import Metal
import simd
import WaveLabCore

/// Matches `FlowUniforms` in WaterFlow.metal.
private struct FlowUniforms {
    var viewport: SIMD2<Float>
    var lengths: SIMD2<Float>
    var obstacle: SIMD2<Float>
    var obstacleRadius: Float
    var scale: Float
    var speedScale: Float
    var vorticityScale: Float
    var nx: UInt32
    var ny: UInt32
    var flags: UInt32
}

/// Draws a `WaterView.flow` picture: a fluid seen from above, as ink in
/// water or, in the data view, as vorticity with the velocity over it.
@MainActor
final class WaterFlowDrawer: PaneDrawer {
    private static let shaderFile = "WaterFlow"
    /// Share of the pane a box with walls fills along its tighter side.
    private static let walledFit: Float = 0.94

    private unowned let session: WaterSession
    private unowned let app: AppModel
    private let kit: RenderKit
    private let pipeline: MTLRenderPipelineState
    private var tracker = RevisionTracker()

    init?(session: WaterSession, app: AppModel, kit: RenderKit) {
        guard let pipeline = kit.renderPipeline(file: Self.shaderFile, vertex: "fullscreen_vert", fragment: "flow_frag") else { return nil }
        self.session = session
        self.app = app
        self.kit = kit
        self.pipeline = pipeline
    }

    func prepare(commands: MTLCommandBuffer) -> Bool {
        guard let state = session.renderState else { return false }
        let (changed, wasReset) = tracker.update(revision: state.revision, resetCount: session.resetCount)
        return changed && !wasReset
    }

    /// Pane units per metre: a periodic box fills the pane along its tighter
    /// side and repeats along the other; a walled one keeps a margin.
    private static func scale(lengths: SIMD2<Float>, pane: SIMD2<Float>, periodic: Bool) -> Float {
        (periodic ? 1 : walledFit) * min(pane.x / lengths.x, pane.y / lengths.y)
    }

    /// Where a point of the pane lies in the box, in metres from its centre.
    /// A periodic box is met wherever the pointer is; a walled one can be missed.
    static func boxPoint(session: WaterSession, paneX: Double, paneY: Double, aspect: Double) -> SIMD2<Float>? {
        guard let scalars = session.renderState?.picture.scalars, scalars.count >= 8 else { return nil }
        let lengths = SIMD2(scalars[0], scalars[1])
        let periodic = scalars[4] != 0
        let pane = SIMD2(Float(max(aspect, 0.1)), 1)
        var point = SIMD2(Float(paneX - 0.5) * pane.x, Float(0.5 - paneY)) / scale(lengths: lengths, pane: pane, periodic: periodic)
        if periodic {
            point -= lengths * (point / lengths).rounded(.toNearestOrAwayFromZero)
        } else if abs(point.x) > 0.5 * lengths.x || abs(point.y) > 0.5 * lengths.y {
            return nil
        }
        return point
    }

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        guard let state = session.renderState, state.picture.view == .flow, state.picture.buffers.count >= 2,
              state.picture.scalars.count >= 8 else { return }
        let scalars = state.picture.scalars
        let lengths = SIMD2(scalars[0], scalars[1])
        let periodic = scalars[4] != 0
        var uniforms = FlowUniforms(
            viewport: viewport,
            lengths: lengths,
            obstacle: SIMD2(scalars[5], scalars[6]),
            obstacleRadius: scalars[7],
            scale: Self.scale(lengths: lengths, pane: viewport, periodic: periodic),
            speedScale: scalars[2],
            vorticityScale: scalars[3],
            nx: UInt32(state.shape.extents[0]),
            ny: UInt32(state.shape.extents[1]),
            flags: (app.waterDataView ? 1 : 0) | (periodic ? 2 : 0)
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(kit.flatState)
        encoder.setFragmentBuffer(state.picture.buffers[0], offset: 0, index: 0)
        encoder.setFragmentBuffer(state.picture.buffers[1], offset: 0, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<FlowUniforms>.stride, index: 2)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}
