import Foundation
import Metal
import simd
import WaveLabCore

/// Matches `ParticleSliceUniforms` in ParticleSlice.metal.
private struct ParticleSliceUniforms {
    var tank: SIMD4<Float>
    var pane: SIMD4<Float>
    var splat: SIMD4<Float>
    var flags: SIMD4<UInt32>
}

/// Draws a `WaterView.particleSlice` picture: a vertical cut through a tank
/// with the particles drawn as one body of water.
///
/// Cost per frame: one quad per particle into the field texture, each about
/// five rest spacings across, one sum down each column of a texture half that
/// size, then one pass over the pane. O(N) vertices and about a hundred
/// texels per particle at most, less the more particles there are.
@MainActor
final class ParticleSliceDrawer: PaneDrawer {
    private static let shaderFile = "ParticleSlice"
    private static let fieldFormat = MTLPixelFormat.rgba16Float
    /// Kernel radius of a splat over the rest spacing.
    private static let splatReach: Float = 2.6
    /// The share of the pane's width and height the tank may take.
    private static let fit = SIMD2<Double>(0.93, 0.74)
    /// Where the tank's centre sits in the pane, from its top left.
    private static let centre = SIMD2<Double>(0.5, 0.535)

    private unowned let session: WaterSession
    private unowned let app: AppModel
    private let kit: RenderKit
    private let splat: MTLRenderPipelineState
    private let coverSum: MTLComputePipelineState
    private let compose: MTLRenderPipelineState
    private var tracker = RevisionTracker()
    private var field: MTLTexture?
    /// Metres of water over each point of the tank, at half the field's resolution.
    private var cover: MTLTexture?
    /// Width in pixels of the pane as last drawn, which sizes the field.
    private var paneWidth: Float = 1600
    private var paneAspect: Float = 2
    private var fieldIsStale = true

    init?(session: WaterSession, app: AppModel, kit: RenderKit) {
        guard let splat = kit.offscreenPipeline(file: Self.shaderFile, vertex: "particle_splat_vert", fragment: "particle_splat_frag",
                                                color: Self.fieldFormat, additive: true),
              let coverSum = kit.computePipeline(file: Self.shaderFile, name: "particle_slice_cover"),
              let compose = kit.renderPipeline(file: Self.shaderFile, vertex: "fullscreen_vert", fragment: "particle_slice_frag") else { return nil }
        self.session = session
        self.app = app
        self.kit = kit
        self.splat = splat
        self.coverSum = coverSum
        self.compose = compose
    }

    /// The share of the pane's width the tank spans, for a tank and a pane of these proportions.
    private static func widthShare(tankAspect: Double, paneAspect: Double) -> Double {
        min(fit.x, fit.y * tankAspect / paneAspect)
    }

    /// Where a point of the pane lies in the slice, in metres from the
    /// tank's centre, or nil outside the tank.
    static func boxPoint(session: WaterSession, paneX: Double, paneY: Double, aspect: Double) -> SIMD2<Float>? {
        let lengths = session.shape.lengths
        let length = Double(lengths[0]), height = Double(lengths[1])
        let perMetre = widthShare(tankAspect: length / height, paneAspect: aspect) / length
        let point = SIMD2((paneX - centre.x) / perMetre, (centre.y - paneY) / (perMetre * aspect))
        return abs(point.x) <= 0.5 * length && abs(point.y) <= 0.5 * height ? SIMD2(Float(point.x), Float(point.y)) : nil
    }

    private func uniforms(_ picture: WaterPicture, field: MTLTexture) -> ParticleSliceUniforms {
        let scalars = picture.scalars
        let length = scalars[0], height = scalars[1], spacing = scalars[2]
        let radius = Self.splatReach * spacing
        let perMetre = Float(Self.widthShare(tankAspect: Double(length / height), paneAspect: Double(paneAspect))) / length
        return ParticleSliceUniforms(
            tank: SIMD4(length, height, 1 / Float(field.width), 1 / Float(field.height)),
            pane: SIMD4(Float(Self.centre.x), Float(Self.centre.y), perMetre, perMetre * paneAspect),
            // A kernel (1 − r²/R²)³ integrates to π R² / 4, and there is one particle per spacing².
            splat: SIMD4(radius, 4 * spacing * spacing / (.pi * radius * radius), scalars[4], 1 / (perMetre * paneWidth)),
            flags: SIMD4(app.waterDataView ? 1 : 0, 0, 0, 0)
        )
    }

    /// The field texture, the tank at about the pane's resolution, and the cover texture.
    private func textures(_ picture: WaterPicture) -> (field: MTLTexture, cover: MTLTexture)? {
        let length = picture.scalars[0], height = picture.scalars[1]
        let share = Float(Self.widthShare(tankAspect: Double(length / height), paneAspect: Double(paneAspect)))
        let width = min(2048, max(256, Int((share * paneWidth).rounded())))
        let rows = max(16, Int((Float(width) * height / length).rounded()))
        if let field, let cover, field.width == width, field.height == rows { return (field, cover) }
        func texture(_ format: MTLPixelFormat, _ usage: MTLTextureUsage, scale: Int = 1) -> MTLTexture? {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width / scale, height: rows / scale, mipmapped: false)
            descriptor.usage = usage
            descriptor.storageMode = .private
            return kit.device.makeTexture(descriptor: descriptor)
        }
        field = texture(Self.fieldFormat, [.renderTarget, .shaderRead])
        cover = texture(.r16Float, [.shaderWrite, .shaderRead], scale: 2)
        fieldIsStale = true
        guard let field, let cover else { return nil }
        return (field, cover)
    }

    func prepare(commands: MTLCommandBuffer) -> Bool {
        guard let state = session.renderState, state.picture.view == .particleSlice, state.picture.buffers.count == 3,
              let (field, cover) = textures(state.picture) else { return false }
        let (changed, wasReset) = tracker.update(revision: state.revision, resetCount: session.resetCount)
        guard changed || fieldIsStale else { return false }
        fieldIsStale = false

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = field
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return false }
        var uniforms = uniforms(state.picture, field: field)
        encoder.setRenderPipelineState(splat)
        for (index, buffer) in state.picture.buffers.enumerated() { encoder.setVertexBuffer(buffer, offset: 0, index: index) }
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<ParticleSliceUniforms>.stride, index: 3)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<ParticleSliceUniforms>.stride, index: 3)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: state.picture.count)
        encoder.endEncoding()

        guard let compute = commands.makeComputeCommandEncoder() else { return false }
        compute.setComputePipelineState(coverSum)
        compute.setTexture(field, index: 0)
        compute.setTexture(cover, index: 1)
        compute.setBytes(&uniforms, length: MemoryLayout<ParticleSliceUniforms>.stride, index: 0)
        compute.dispatchThreads(MTLSize(width: cover.width, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(64, coverSum.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        compute.endEncoding()
        return changed && !wasReset
    }

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        // The field follows the pane's size from the next frame on.
        paneWidth = max(viewport.x, 1)
        paneAspect = max(viewport.x / max(viewport.y, 1), 0.1)
        guard let state = session.renderState, state.picture.view == .particleSlice, let field, let cover else { return }
        var uniforms = uniforms(state.picture, field: field)
        encoder.setRenderPipelineState(compose)
        encoder.setDepthStencilState(kit.flatState)
        encoder.setFragmentTexture(field, index: 0)
        encoder.setFragmentTexture(cover, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<ParticleSliceUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}
