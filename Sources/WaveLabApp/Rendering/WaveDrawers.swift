import Foundation
import Metal
import simd
import WaveLabCore

// Uniform layouts matching WaveViews.metal.
private struct WaterfallUniforms {
    var n: UInt32
    var width: UInt32
    var row: UInt32
    var zoom: Float
    var dilution: Float
}

private struct TankUniforms {
    var n: UInt32
    var waterfallHeight: UInt32
    var waterfallHead: UInt32
    var highlight: UInt32
    var flags: UInt32
    var refAmp: Float
    var maxY: Float
    var energyScale: Float
    var split: Float
    var zoom: Float
    var dilution: Float
    var trapOmega2: Float
    var boxLength: Float
    var pad: Float = 0
    var viewport: SIMD2<Float>
}

private struct SurfaceUniforms {
    var mvp: simd_float4x4
    var cameraPos: SIMD3<Float>
    var nx: UInt32
    var ny: UInt32
    var mesh: UInt32
    var flags: UInt32
    var refAmp: Float
    var heightScale: Float
    var zoom: Float
    var dilution: Float
}

private struct PackUniforms {
    var nx: UInt32
    var ny: UInt32
    var nz: UInt32
    var nw: UInt32
    var wSlice: Float
}

private struct VolumeUniforms {
    var invViewProj: simd_float4x4
    var cameraPos: SIMD3<Float>
    var flags: UInt32
    var refAmp: Float
    var gain: Float
    var zoom: Float
    var steps: UInt32
    var viewport: SIMD2<Float>
}

private let shaderFile = "WaveViews"

/// How the wave views map the simulated field to the picture: the stretch of
/// an expanding box and the options chosen in the sidebar.
private struct WaveViewTransform {
    let zoom: Float
    let dilution: Float
    let refAmp: Float
    let flags: UInt32

    @MainActor
    init(app: AppModel, session: SimulationSession) {
        let d = session.diagnostics
        let physical = app.physicalView && session.isExpanding
        zoom = physical ? Float(1 / max(d.scaleFactor, 1e-6)) : 1
        dilution = physical ? Float(d.dilution) : 1
        refAmp = Float(max(session.model.referenceAmplitude(session.parameters), 0.2))
        flags = (app.showPhase ? 1 : 0) | (app.showRealPart ? 2 : 0) | (app.showEnergyDensities ? 4 : 0) | (app.showThresholds ? 8 : 0)
    }
}

/// The drawer for a wave session's current dimension.
@MainActor
func makeWaveDrawer(session: SimulationSession, app: AppModel, kit: RenderKit) -> (any PaneDrawer)? {
    switch session.dimension {
    case 1: return TankDrawer(session: session, app: app, kit: kit)
    case 2: return WaveSurfaceDrawer(session: session, app: app, kit: kit)
    default: return VolumeDrawer(session: session, app: app, kit: kit)
    }
}

// MARK: - 1D

/// The tank above, the space-time waterfall below.
@MainActor
final class TankDrawer: PaneDrawer {
    /// Fraction of the pane's height the tank takes.
    static let split: Float = 0.64
    private static let waterfallRows = 256

    private unowned let session: SimulationSession
    private unowned let app: AppModel
    private let device: MTLDevice
    private let pipeline: MTLRenderPipelineState
    private let flatState: MTLDepthStencilState
    private let waterfallKernel: MTLComputePipelineState

    private var tracker = RevisionTracker()
    private var waterfall: MTLTexture?
    private var waterfallHead = 0
    private var physicalView: Bool?

    init?(session: SimulationSession, app: AppModel, kit: RenderKit) {
        guard let pipeline = kit.renderPipeline(file: shaderFile, vertex: "fullscreen_vert", fragment: "tank_frag"),
              let kernel = kit.computePipeline(file: shaderFile, name: "write_waterfall_row") else { return nil }
        self.session = session
        self.app = app
        self.device = kit.device
        self.pipeline = pipeline
        self.flatState = kit.flatState
        self.waterfallKernel = kernel
    }

    func prepare(commands: MTLCommandBuffer) -> Bool {
        guard let state = session.renderState else { return false }
        let (changed, wasReset) = tracker.update(revision: state.revision, resetCount: session.resetCount)
        let reset = wasReset || physicalView != app.physicalView
        physicalView = app.physicalView

        let width = state.shape.extents[0]
        if waterfall?.width != width || reset {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: width, height: Self.waterfallRows, mipmapped: false)
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .shared
            let texture = device.makeTexture(descriptor: descriptor)!
            let zeros = [UInt16](repeating: 0, count: width * Self.waterfallRows * 2)
            texture.replace(region: MTLRegionMake2D(0, 0, width, Self.waterfallRows), mipmapLevel: 0, withBytes: zeros, bytesPerRow: width * 2 * MemoryLayout<UInt16>.stride)
            waterfall = texture
            waterfallHead = 0
        } else if !changed {
            return false
        }
        guard let texture = waterfall, let encoder = commands.makeComputeCommandEncoder() else { return changed && !wasReset }
        let view = WaveViewTransform(app: app, session: session)
        waterfallHead = (waterfallHead + 1) % Self.waterfallRows
        var uniforms = WaterfallUniforms(n: UInt32(width), width: UInt32(width), row: UInt32(waterfallHead), zoom: view.zoom, dilution: view.dilution)
        encoder.setComputePipelineState(waterfallKernel)
        encoder.setBuffer(state.field, offset: 0, index: 0)
        encoder.setTexture(texture, index: 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<WaterfallUniforms>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: width, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        return changed && !wasReset
    }

    private var highlightCode: UInt32 {
        switch app.highlight {
        case .none: return 0
        case .timeEvolution: return 1
        case .dispersionKinetic: return 2
        case .nonlinearityPotential: return 3
        case .totalHamiltonian: return 4
        case .dispersionSpectrum: return 5
        case .trapOrExpansion: return 6
        case .gravityPotential: return 7
        }
    }

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        guard let state = session.renderState, let waterfall else { return }
        let view = WaveViewTransform(app: app, session: session)
        let peak = Float(session.diagnostics.maxAmplitude) * view.dilution
        var uniforms = TankUniforms(
            n: UInt32(state.shape.extents[0]),
            waterfallHeight: UInt32(Self.waterfallRows),
            waterfallHead: UInt32(waterfallHead),
            highlight: highlightCode,
            flags: view.flags,
            refAmp: view.refAmp,
            maxY: max(view.refAmp * 3.55, min(peak * 1.15, 7.5 * view.refAmp)),
            energyScale: 0.20 / max(view.refAmp * view.refAmp, 0.25),
            split: Self.split,
            zoom: view.zoom,
            dilution: view.dilution,
            trapOmega2: Float(session.model.trapStrength(session.parameters)),
            boxLength: state.shape.lengths[0],
            viewport: viewport
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(flatState)
        encoder.setFragmentBuffer(state.field, offset: 0, index: 0)
        encoder.setFragmentBuffer(state.gradientDensity, offset: 0, index: 1)
        encoder.setFragmentBuffer(state.potentialDensity, offset: 0, index: 2)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<TankUniforms>.stride, index: 3)
        encoder.setFragmentTexture(waterfall, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}

// MARK: - 2D

/// The field's amplitude as a lit height field.
@MainActor
final class WaveSurfaceDrawer: PaneDrawer {
    private unowned let session: SimulationSession
    private unowned let app: AppModel
    private let kit: RenderKit
    private let pipeline: MTLRenderPipelineState
    private var tracker = RevisionTracker()

    init?(session: SimulationSession, app: AppModel, kit: RenderKit) {
        guard let pipeline = kit.renderPipeline(file: shaderFile, vertex: "surface_vert", fragment: "surface_frag") else { return nil }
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

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        guard let state = session.renderState else { return }
        let view = WaveViewTransform(app: app, session: session)
        let size = RenderKit.meshSize(for: state.shape.extents)
        let indices = kit.mesh(size)
        let camera = session.camera
        let aspect = max(viewport.x / max(viewport.y, 1), 0.1)
        let eye = camera.position(distance: camera.distance * OrbitCamera.fitFactor(aspect))
        var uniforms = SurfaceUniforms(
            mvp: OrbitCamera.perspective(fovY: 0.72, aspect: aspect, near: 0.1, far: 50) * OrbitCamera.lookAt(eye: eye, target: SIMD3(0, 0.35, 0)),
            cameraPos: eye,
            nx: UInt32(state.shape.extents[0]),
            ny: UInt32(state.shape.extents[1]),
            mesh: UInt32(size),
            flags: view.flags,
            refAmp: view.refAmp,
            heightScale: 0.62 / max(view.refAmp, 0.35),
            zoom: view.zoom,
            dilution: view.dilution
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(kit.depthState)
        encoder.setVertexBuffer(state.field, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<SurfaceUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<SurfaceUniforms>.stride, index: 1)
        encoder.drawIndexedPrimitives(type: .triangle, indexCount: indices.count, indexType: .uint32, indexBuffer: indices.buffer, indexBufferOffset: 0)
    }
}

// MARK: - 3D and 4D

/// The field, or a slice of it along the fourth axis, ray marched as a volume.
@MainActor
final class VolumeDrawer: PaneDrawer {
    private unowned let session: SimulationSession
    private unowned let app: AppModel
    private let device: MTLDevice
    private let pipeline: MTLRenderPipelineState
    private let flatState: MTLDepthStencilState
    private let packKernel: MTLComputePipelineState

    private var tracker = RevisionTracker()
    private var volume: MTLTexture?
    private var packedSlice = -1.0

    init?(session: SimulationSession, app: AppModel, kit: RenderKit) {
        guard let pipeline = kit.renderPipeline(file: shaderFile, vertex: "fullscreen_vert", fragment: "volume_frag"),
              let kernel = kit.computePipeline(file: shaderFile, name: "pack_volume") else { return nil }
        self.session = session
        self.app = app
        self.device = kit.device
        self.pipeline = pipeline
        self.flatState = kit.flatState
        self.packKernel = kernel
    }

    func prepare(commands: MTLCommandBuffer) -> Bool {
        guard let state = session.renderState else { return false }
        let (changed, wasReset) = tracker.update(revision: state.revision, resetCount: session.resetCount)
        guard changed || packedSlice != session.wSlice || volume == nil else { return false }

        let extents = state.shape.extents
        if volume?.width != extents[0] || volume?.height != extents[1] || volume?.depth != extents[2] {
            let descriptor = MTLTextureDescriptor()
            descriptor.textureType = .type3D
            descriptor.pixelFormat = .rg16Float
            descriptor.width = extents[0]
            descriptor.height = extents[1]
            descriptor.depth = extents[2]
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .private
            volume = device.makeTexture(descriptor: descriptor)
        }
        guard let volume, let encoder = commands.makeComputeCommandEncoder() else { return changed && !wasReset }
        var uniforms = PackUniforms(nx: UInt32(extents[0]), ny: UInt32(extents[1]), nz: UInt32(extents[2]),
                                    nw: UInt32(extents.count > 3 ? extents[3] : 1), wSlice: Float(session.wSlice))
        encoder.setComputePipelineState(packKernel)
        encoder.setBuffer(state.field, offset: 0, index: 0)
        encoder.setTexture(volume, index: 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<PackUniforms>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: extents[0], height: extents[1], depth: extents[2]),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        encoder.endEncoding()
        packedSlice = session.wSlice
        return changed && !wasReset
    }

    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>) {
        guard let state = session.renderState, let volume else { return }
        let view = WaveViewTransform(app: app, session: session)
        let camera = session.camera
        let aspect = max(viewport.x / max(viewport.y, 1), 0.1)
        let eye = camera.position(distance: max(2.2, min(8, camera.distance * 0.70)) * OrbitCamera.fitFactor(aspect))
        let viewProjection = OrbitCamera.perspective(fovY: 0.75, aspect: aspect, near: 0.1, far: 40) * OrbitCamera.lookAt(eye: eye, target: .zero)
        var uniforms = VolumeUniforms(
            invViewProj: viewProjection.inverse,
            cameraPos: eye,
            flags: view.flags,
            refAmp: view.refAmp,
            gain: 2.35,
            zoom: view.zoom,
            // Enough samples to cross each cell about once.
            steps: UInt32(min(224, 96 + state.shape.extents[0] / 2)),
            viewport: viewport
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(flatState)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<VolumeUniforms>.stride, index: 0)
        encoder.setFragmentTexture(volume, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}
