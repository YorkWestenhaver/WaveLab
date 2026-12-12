import Foundation
import Metal
import MetalKit
import simd
import WaveLabCore

// Uniform layouts matching RenderShaders.metal.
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

/// GPU resources one pane accumulates between frames.
private final class PaneResources {
    var waterfall: MTLTexture?
    var waterfallHead = 0
    var volume: MTLTexture?
    var revision: UInt64 = .max
    var resetCount = -1
    var packedSlice = -1.0
    var physicalView: Bool?
}

/// Draws every session on stage into one view, side by side, and hands each
/// finished frame to the recorder.
///
/// Drawing never waits on the GPU. The simulation and the renderer share one
/// command queue, so a frame always sees a field between two steps.
@MainActor
final class FieldRenderer: NSObject, MTKViewDelegate {
    static let tankSplit: Float = 0.64
    private static let waterfallRows = 256
    private static let maxMesh = 512

    private let app: AppModel
    private let device: MTLDevice
    private let queue: MTLCommandQueue

    private let tankPipeline: MTLRenderPipelineState
    private let surfacePipeline: MTLRenderPipelineState
    private let volumePipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let waterfallKernel: MTLComputePipelineState
    private let packKernel: MTLComputePipelineState

    private var panes: [UUID: PaneResources] = [:]
    private var meshIndices: [Int: (buffer: MTLBuffer, count: Int)] = [:]
    private var frameStamp = CFAbsoluteTimeGetCurrent()
    private var framesSinceStamp = 0

    init?(app: AppModel, view: MTKView) {
        let device = app.context.device
        self.app = app
        self.device = device
        self.queue = app.context.queue

        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.022, green: 0.042, blue: 0.084, alpha: 1)
        view.preferredFramesPerSecond = 60
        // The recorder copies out of the drawable.
        view.framebufferOnly = false

        guard let url = Bundle.module.url(forResource: "RenderShaders", withExtension: "metal"),
              let source = try? String(contentsOf: url, encoding: .utf8),
              let library = try? device.makeLibrary(source: source, options: nil) else { return nil }

        func renderPipeline(_ vertex: String, _ fragment: String) -> MTLRenderPipelineState? {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = library.makeFunction(name: vertex)
            descriptor.fragmentFunction = library.makeFunction(name: fragment)
            descriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
            descriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
            return try? device.makeRenderPipelineState(descriptor: descriptor)
        }
        func computePipeline(_ name: String) -> MTLComputePipelineState? {
            library.makeFunction(name: name).flatMap { try? device.makeComputePipelineState(function: $0) }
        }
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true

        guard let tank = renderPipeline("fullscreen_vert", "tank_frag"),
              let surface = renderPipeline("surface_vert", "surface_frag"),
              let volume = renderPipeline("fullscreen_vert", "volume_frag"),
              let depthState = device.makeDepthStencilState(descriptor: depth),
              let waterfall = computePipeline("write_waterfall_row"),
              let pack = computePipeline("pack_volume") else { return nil }
        self.tankPipeline = tank
        self.surfacePipeline = surface
        self.volumePipeline = volume
        self.depthState = depthState
        self.waterfallKernel = waterfall
        self.packKernel = pack
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        app.frameTick()
        measureFrameRate()

        let sessions = app.sessions
        panes = panes.filter { id, _ in sessions.contains { $0.id == id } }

        guard let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commands = queue.makeCommandBuffer() else { return }

        // Compute passes first: waterfall rows and volume textures.
        var advanced = false
        for session in sessions {
            guard let state = session.renderState else { continue }
            let pane = resources(for: session)
            let changed = state.revision != pane.revision
            let wasReset = session.resetCount != pane.resetCount
            advanced = advanced || (changed && !wasReset)
            switch state.shape.rank {
            case 1:
                updateWaterfall(pane, state: state, view: viewTransform(session), changed: changed, reset: wasReset || pane.physicalView != app.physicalView, commands: commands)
            case 2:
                break
            default:
                if changed || pane.packedSlice != session.wSlice || pane.volume == nil {
                    packVolume(pane, state: state, slice: session.wSlice, commands: commands)
                }
            }
            pane.revision = state.revision
            pane.resetCount = session.resetCount
            pane.physicalView = app.physicalView
        }

        if let encoder = commands.makeRenderCommandEncoder(descriptor: pass) {
            let size = view.drawableSize
            let scale = size.width / max(view.bounds.width, 1)
            let gap = AppModel.paneGap * scale
            let paneWidth = (size.width - gap * Double(sessions.count - 1)) / Double(sessions.count)
            for (index, session) in sessions.enumerated() {
                guard let state = session.renderState, paneWidth >= 1 else { continue }
                let x = Double(index) * (paneWidth + gap)
                encoder.setViewport(MTLViewport(originX: x, originY: 0, width: paneWidth, height: size.height, znear: 0, zfar: 1))
                let left = Int(x.rounded())
                encoder.setScissorRect(MTLScissorRect(x: left, y: 0, width: max(1, min(Int(paneWidth.rounded()), Int(size.width) - left)), height: Int(size.height)))
                let viewport = SIMD2<Float>(Float(paneWidth), Float(size.height))
                switch state.shape.rank {
                case 1: drawTank(encoder, session: session, state: state, viewport: viewport)
                case 2: drawSurface(encoder, session: session, state: state, viewport: viewport)
                default: drawVolume(encoder, session: session, state: state, viewport: viewport)
                }
            }
            encoder.endEncoding()
        }

        app.recorder.capture(drawable.texture, commands: commands, advanced: advanced)

        commands.addCompletedHandler { [weak app] completed in
            let milliseconds = (completed.gpuEndTime - completed.gpuStartTime) * 1000
            Task { @MainActor in
                guard let app else { return }
                app.renderMilliseconds += 0.1 * (milliseconds - app.renderMilliseconds)
            }
        }
        commands.present(drawable)
        commands.commit()
    }

    // MARK: - View state

    private struct ViewTransform {
        var zoom: Float
        var dilution: Float
        var refAmp: Float
        var flags: UInt32
    }

    private func viewTransform(_ session: SimulationSession) -> ViewTransform {
        let d = session.diagnostics
        let physical = app.physicalView && session.isExpanding
        let flags: UInt32 = (app.showPhase ? 1 : 0) | (app.showRealPart ? 2 : 0) | (app.showEnergyDensities ? 4 : 0) | (app.showThresholds ? 8 : 0)
        return ViewTransform(
            zoom: physical ? Float(1 / max(d.scaleFactor, 1e-6)) : 1,
            dilution: physical ? Float(d.dilution) : 1,
            refAmp: Float(max(session.model.referenceAmplitude(session.parameters), 0.2)),
            flags: flags
        )
    }

    private func resources(for session: SimulationSession) -> PaneResources {
        if let pane = panes[session.id] { return pane }
        let pane = PaneResources()
        panes[session.id] = pane
        return pane
    }

    private func measureFrameRate() {
        framesSinceStamp += 1
        let now = CFAbsoluteTimeGetCurrent()
        if now - frameStamp >= 0.5 {
            app.framesPerSecond = Double(framesSinceStamp) / (now - frameStamp)
            framesSinceStamp = 0
            frameStamp = now
        }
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

    // MARK: - 1D

    private func updateWaterfall(_ pane: PaneResources, state: RenderState, view: ViewTransform, changed: Bool, reset: Bool, commands: MTLCommandBuffer) {
        let width = state.shape.extents[0]
        if pane.waterfall?.width != width || reset {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: width, height: Self.waterfallRows, mipmapped: false)
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .shared
            let texture = device.makeTexture(descriptor: descriptor)!
            let zeros = [UInt16](repeating: 0, count: width * Self.waterfallRows * 2)
            texture.replace(region: MTLRegionMake2D(0, 0, width, Self.waterfallRows), mipmapLevel: 0, withBytes: zeros, bytesPerRow: width * 2 * MemoryLayout<UInt16>.stride)
            pane.waterfall = texture
            pane.waterfallHead = 0
        } else if !changed {
            return
        }
        guard let texture = pane.waterfall, let encoder = commands.makeComputeCommandEncoder() else { return }
        pane.waterfallHead = (pane.waterfallHead + 1) % Self.waterfallRows
        var uniforms = WaterfallUniforms(n: UInt32(width), width: UInt32(width), row: UInt32(pane.waterfallHead), zoom: view.zoom, dilution: view.dilution)
        encoder.setComputePipelineState(waterfallKernel)
        encoder.setBuffer(state.field, offset: 0, index: 0)
        encoder.setTexture(texture, index: 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<WaterfallUniforms>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: width, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func drawTank(_ encoder: MTLRenderCommandEncoder, session: SimulationSession, state: RenderState, viewport: SIMD2<Float>) {
        guard let waterfall = panes[session.id]?.waterfall else { return }
        let view = viewTransform(session)
        let peak = Float(session.diagnostics.maxAmplitude) * view.dilution
        var uniforms = TankUniforms(
            n: UInt32(state.shape.extents[0]),
            waterfallHeight: UInt32(Self.waterfallRows),
            waterfallHead: UInt32(panes[session.id]?.waterfallHead ?? 0),
            highlight: highlightCode,
            flags: view.flags,
            refAmp: view.refAmp,
            maxY: max(view.refAmp * 3.55, min(peak * 1.15, 7.5 * view.refAmp)),
            energyScale: 0.20 / max(view.refAmp * view.refAmp, 0.25),
            split: Self.tankSplit,
            zoom: view.zoom,
            dilution: view.dilution,
            trapOmega2: Float(session.model.trapStrength(session.parameters)),
            boxLength: state.shape.lengths[0],
            viewport: viewport
        )
        encoder.setRenderPipelineState(tankPipeline)
        encoder.setFragmentBuffer(state.field, offset: 0, index: 0)
        encoder.setFragmentBuffer(state.gradientDensity, offset: 0, index: 1)
        encoder.setFragmentBuffer(state.potentialDensity, offset: 0, index: 2)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<TankUniforms>.stride, index: 3)
        encoder.setFragmentTexture(waterfall, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    // MARK: - 2D

    /// Triangle indices of a square mesh, built once per mesh size.
    private func mesh(_ size: Int) -> (buffer: MTLBuffer, count: Int) {
        if let cached = meshIndices[size] { return cached }
        var indices: [UInt32] = []
        indices.reserveCapacity((size - 1) * (size - 1) * 6)
        for y in 0..<(size - 1) {
            for x in 0..<(size - 1) {
                let i0 = UInt32(y * size + x)
                let i2 = i0 + UInt32(size)
                indices.append(contentsOf: [i0, i2, i0 + 1, i0 + 1, i2, i2 + 1])
            }
        }
        let buffer = device.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
        meshIndices[size] = (buffer, indices.count)
        return (buffer, indices.count)
    }

    private func drawSurface(_ encoder: MTLRenderCommandEncoder, session: SimulationSession, state: RenderState, viewport: SIMD2<Float>) {
        let view = viewTransform(session)
        let size = min(max(state.shape.extents[0], state.shape.extents[1]), Self.maxMesh)
        let indices = mesh(size)
        let camera = session.camera
        let aspect = max(viewport.x / max(viewport.y, 1), 0.1)
        let eye = Self.orbitPosition(distance: camera.distance * Self.fitFactor(aspect), yaw: camera.yaw, pitch: camera.pitch)
        var uniforms = SurfaceUniforms(
            mvp: Self.perspective(fovY: 0.72, aspect: aspect, near: 0.1, far: 50) * Self.lookAt(eye: eye, target: SIMD3(0, 0.35, 0)),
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
        encoder.setRenderPipelineState(surfacePipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBuffer(state.field, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<SurfaceUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<SurfaceUniforms>.stride, index: 1)
        encoder.drawIndexedPrimitives(type: .triangle, indexCount: indices.count, indexType: .uint32, indexBuffer: indices.buffer, indexBufferOffset: 0)
    }

    // MARK: - 3D and 4D

    private func packVolume(_ pane: PaneResources, state: RenderState, slice: Double, commands: MTLCommandBuffer) {
        let extents = state.shape.extents
        if pane.volume?.width != extents[0] || pane.volume?.height != extents[1] || pane.volume?.depth != extents[2] {
            let descriptor = MTLTextureDescriptor()
            descriptor.textureType = .type3D
            descriptor.pixelFormat = .rg16Float
            descriptor.width = extents[0]
            descriptor.height = extents[1]
            descriptor.depth = extents[2]
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .private
            pane.volume = device.makeTexture(descriptor: descriptor)
        }
        guard let volume = pane.volume, let encoder = commands.makeComputeCommandEncoder() else { return }
        var uniforms = PackUniforms(nx: UInt32(extents[0]), ny: UInt32(extents[1]), nz: UInt32(extents[2]),
                                    nw: UInt32(extents.count > 3 ? extents[3] : 1), wSlice: Float(slice))
        encoder.setComputePipelineState(packKernel)
        encoder.setBuffer(state.field, offset: 0, index: 0)
        encoder.setTexture(volume, index: 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<PackUniforms>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: extents[0], height: extents[1], depth: extents[2]),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        encoder.endEncoding()
        pane.packedSlice = slice
    }

    private func drawVolume(_ encoder: MTLRenderCommandEncoder, session: SimulationSession, state: RenderState, viewport: SIMD2<Float>) {
        guard let volume = panes[session.id]?.volume else { return }
        let view = viewTransform(session)
        let camera = session.camera
        let aspect = max(viewport.x / max(viewport.y, 1), 0.1)
        let eye = Self.orbitPosition(distance: max(2.2, min(8, camera.distance * 0.70)) * Self.fitFactor(aspect), yaw: camera.yaw, pitch: camera.pitch)
        let viewProjection = Self.perspective(fovY: 0.75, aspect: aspect, near: 0.1, far: 40) * Self.lookAt(eye: eye, target: .zero)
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
        encoder.setRenderPipelineState(volumePipeline)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<VolumeUniforms>.stride, index: 0)
        encoder.setFragmentTexture(volume, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    // MARK: - Camera

    /// Pulls the camera back in a narrow pane so the box still fits across it.
    private static func fitFactor(_ aspect: Float) -> Float { max(1, 1.25 / aspect) }

    private static func orbitPosition(distance: Float, yaw: Float, pitch: Float) -> SIMD3<Float> {
        let p = max(-1.35, min(1.35, pitch))
        return SIMD3(distance * cos(p) * sin(yaw), distance * sin(p), distance * cos(p) * cos(yaw))
    }

    private static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>) -> simd_float4x4 {
        let f = simd_normalize(target - eye)
        let s = simd_normalize(simd_cross(f, SIMD3(0, 1, 0)))
        let u = simd_cross(s, f)
        return simd_float4x4(columns: (
            SIMD4(s.x, u.x, -f.x, 0),
            SIMD4(s.y, u.y, -f.y, 0),
            SIMD4(s.z, u.z, -f.z, 0),
            SIMD4(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
        ))
    }

    private static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1 / tan(fovY * 0.5)
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4(ys / aspect, 0, 0, 0),
            SIMD4(0, ys, 0, 0),
            SIMD4(0, 0, zs, -1),
            SIMD4(0, 0, near * zs, 0)
        ))
    }
}
