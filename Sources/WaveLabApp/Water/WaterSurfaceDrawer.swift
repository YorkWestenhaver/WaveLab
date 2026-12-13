import Foundation
import Metal
import simd
import WaveLabCore

/// Matches `WaterSurfaceUniforms` in WaterSurface.metal.
private struct WaterSurfaceUniforms {
    var viewProjection: simd_float4x4
    var inverseViewProjection: simd_float4x4
    var cameraPos: SIMD3<Float>
    var scale: Float
    var vertical: Float
    var reference: Float
    var depth: Float
    var sun: SIMD3<Float>
    var lengths: SIMD2<Float>
    var nx: UInt32
    var ny: UInt32
    var mesh: UInt32
    var flags: UInt32
    var skirt: Float
    var time: Float
}

/// Draws a `WaterView.surface` picture as a block of sea under a sky, over
/// its bed when the picture brings one.
@MainActor
final class WaterSurfaceDrawer: PaneDrawer {
    private static let shaderFile = "WaterSurface"
    /// World size of the patch's longer side.
    private static let extent: Float = 4.4
    private static let fieldOfView: Float = 0.72
    /// Low, to one side of the default camera and a little behind it: slopes
    /// read by their shading, and the sun's own reflection falls off the block.
    private static let sun = simd_normalize(SIMD3<Float>(-0.86, 0.47, 0.08))
    /// How far the block's sides reach below the still-water level over deep
    /// water, and below the lowest ground of a picture with a bed. World units.
    private static let skirt: Float = 0.42
    private static let groundSkirt: Float = 0.16

    private unowned let session: WaterSession
    private unowned let app: AppModel
    private let kit: RenderKit
    private let backdrop: MTLRenderPipelineState
    private let surface: MTLRenderPipelineState
    private let skirt: MTLRenderPipelineState
    private var tracker = RevisionTracker()

    init?(session: WaterSession, app: AppModel, kit: RenderKit) {
        guard let backdrop = kit.renderPipeline(file: Self.shaderFile, vertex: "fullscreen_vert", fragment: "water_backdrop_frag"),
              let surface = kit.renderPipeline(file: Self.shaderFile, vertex: "water_surface_vert", fragment: "water_surface_frag"),
              let skirt = kit.renderPipeline(file: Self.shaderFile, vertex: "water_skirt_vert", fragment: "water_surface_frag") else { return nil }
        self.session = session
        self.app = app
        self.kit = kit
        self.backdrop = backdrop
        self.surface = surface
        self.skirt = skirt
    }

    func prepare(commands: MTLCommandBuffer) -> Bool {
        guard let state = session.renderState else { return false }
        let (changed, wasReset) = tracker.update(revision: state.revision, resetCount: session.resetCount)
        return changed && !wasReset
    }

    /// The camera for a pane of the given aspect: where it sits and its
    /// combined view and projection.
    private static func view(camera: OrbitCamera, aspect: Float) -> (eye: SIMD3<Float>, viewProjection: simd_float4x4) {
        let eye = camera.position(distance: camera.distance * OrbitCamera.fitFactor(aspect))
        let projection = OrbitCamera.perspective(fovY: fieldOfView, aspect: aspect, near: 0.1, far: 60)
        return (eye, projection * OrbitCamera.lookAt(eye: eye, target: SIMD3(0, -0.1, 0)))
    }

    /// World units per metre for a patch of the given side lengths.
    private static func scale(_ lengths: [Float]) -> Float { extent / max(lengths[0], lengths[1]) }

    /// Where the pointer's ray meets the still-water plane, in metres from
    /// the centre of the box, or nil when it misses the box.
    static func boxPoint(session: WaterSession, paneX: Double, paneY: Double, aspect: Double) -> SIMD2<Float>? {
        let lengths = session.shape.lengths
        let (eye, viewProjection) = view(camera: session.camera, aspect: Float(max(aspect, 0.1)))
        let far = viewProjection.inverse * SIMD4<Float>(Float(paneX) * 2 - 1, 1 - Float(paneY) * 2, 1, 1)
        let direction = simd_normalize(SIMD3(far.x, far.y, far.z) / far.w - eye)
        guard direction.y < -1e-4 else { return nil }
        let hit = eye - direction * (eye.y / direction.y)
        let point = SIMD2(hit.x, hit.z) / scale(lengths)
        return abs(point.x) <= 0.5 * lengths[0] && abs(point.y) <= 0.5 * lengths[1] ? point : nil
    }

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        guard let state = session.renderState, state.picture.view == .surface, let field = state.picture.buffers.first,
              state.picture.scalars.count >= 4 else { return }
        let scalars = state.picture.scalars
        let aspect = max(viewport.x / max(viewport.y, 1), 0.1)
        let (eye, viewProjection) = Self.view(camera: session.camera, aspect: aspect)
        let mesh = RenderKit.meshSize(for: state.shape.extents)
        let indices = kit.mesh(mesh)
        let bed = state.picture.buffers.count > 1 ? state.picture.buffers[1] : nil
        let scale = Self.scale([scalars[0], scalars[1]])
        let vertical = Float(app.waterVerticalScale)
        var uniforms = WaterSurfaceUniforms(
            viewProjection: viewProjection,
            inverseViewProjection: viewProjection.inverse,
            cameraPos: eye,
            scale: scale,
            vertical: vertical,
            reference: scalars[2],
            depth: scalars[3],
            sun: Self.sun,
            lengths: SIMD2(scalars[0], scalars[1]),
            nx: UInt32(state.shape.extents[0]),
            ny: UInt32(state.shape.extents[1]),
            mesh: UInt32(mesh),
            flags: (app.waterDataView ? 1 : 0) | (bed == nil ? 0 : 2),
            skirt: bed == nil ? Self.skirt : scalars[3] * scale * vertical + Self.groundSkirt,
            time: Float(session.diagnostics.time)
        )
        let bytes = MemoryLayout<WaterSurfaceUniforms>.stride
        encoder.setVertexBuffer(field, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: bytes, index: 1)
        encoder.setFragmentBuffer(field, offset: 0, index: 0)
        encoder.setFragmentBytes(&uniforms, length: bytes, index: 1)
        // The shaders read the bed only when the flag says it is there, but the slot must hold a buffer.
        encoder.setVertexBuffer(bed ?? field, offset: 0, index: 2)
        encoder.setFragmentBuffer(bed ?? field, offset: 0, index: 2)

        encoder.setRenderPipelineState(backdrop)
        encoder.setDepthStencilState(kit.flatState)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        encoder.setDepthStencilState(kit.depthState)
        encoder.setRenderPipelineState(surface)
        encoder.drawIndexedPrimitives(type: .triangle, indexCount: indices.count, indexType: .uint32, indexBuffer: indices.buffer, indexBufferOffset: 0)

        encoder.setRenderPipelineState(skirt)
        for edge in 0..<4 {
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: edge * 2 * mesh, vertexCount: 2 * mesh)
        }
    }
}
