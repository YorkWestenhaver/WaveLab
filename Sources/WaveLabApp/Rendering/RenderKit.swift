import Foundation
import Metal
import WaveLabCore

/// Draws one pane's picture. A drawer belongs to one session and keeps
/// whatever GPU resources its view accumulates between frames.
///
/// To add a view: write a drawer and its shader file, and return the drawer
/// from the stage's `drawer` closure for the sessions that want it.
@MainActor
protocol PaneDrawer: AnyObject {
    /// Compute work before the render pass. Returns true when the picture
    /// moved forward in time since the last call, as opposed to a reset.
    func prepare(commands: MTLCommandBuffer) -> Bool
    func draw(_ encoder: MTLRenderCommandEncoder, viewport: SIMD2<Float>)
}

/// Tells a drawer whether its session's state changed since the last frame.
struct RevisionTracker {
    private var revision: UInt64 = .max
    private var resetCount = -1

    /// `changed`: the state differs from last time. `reset`: it was rebuilt.
    mutating func update(revision newRevision: UInt64, resetCount newResetCount: Int) -> (changed: Bool, reset: Bool) {
        let result = (newRevision != revision, newResetCount != resetCount)
        revision = newRevision
        resetCount = newResetCount
        return result
    }
}

/// Compiled shaders, pipelines and meshes, shared by every drawer and kept
/// for the life of the app, so switching pages or views compiles nothing twice.
@MainActor
final class RenderKit {
    static let colorFormat = MTLPixelFormat.bgra8Unorm
    static let depthFormat = MTLPixelFormat.depth32Float
    private static let maxMesh = 512

    let device: MTLDevice
    let queue: MTLCommandQueue
    /// Depth test and write, for meshes.
    let depthState: MTLDepthStencilState
    /// No depth test, for fullscreen passes.
    let flatState: MTLDepthStencilState

    private var libraries: [String: MTLLibrary] = [:]
    private var renderPipelines: [String: MTLRenderPipelineState] = [:]
    private var computePipelines: [String: MTLComputePipelineState] = [:]
    private var meshIndices: [Int: (buffer: MTLBuffer, count: Int)] = [:]

    init(context: GPUContext) {
        device = context.device
        queue = context.queue
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depth)!
        flatState = device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor())!
    }

    private static func source(_ file: String) -> String? {
        Bundle.module.url(forResource: file, withExtension: "metal", subdirectory: "Shaders").flatMap { try? String(contentsOf: $0, encoding: .utf8) }
    }

    /// Common.metal with the named shader file appended, compiled once.
    private func library(_ file: String) -> MTLLibrary? {
        if let cached = libraries[file] { return cached }
        guard let common = Self.source("Common"), let source = Self.source(file) else { return nil }
        do {
            let library = try device.makeLibrary(source: common + "\n" + source, options: nil)
            libraries[file] = library
            return library
        } catch {
            assertionFailure("\(file).metal: \(error.localizedDescription)")
            return nil
        }
    }

    func renderPipeline(file: String, vertex: String, fragment: String) -> MTLRenderPipelineState? {
        let key = "\(file)/\(vertex)/\(fragment)"
        if let cached = renderPipelines[key] { return cached }
        guard let library = library(file) else { return nil }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: vertex)
        descriptor.fragmentFunction = library.makeFunction(name: fragment)
        descriptor.colorAttachments[0].pixelFormat = Self.colorFormat
        descriptor.depthAttachmentPixelFormat = Self.depthFormat
        let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        renderPipelines[key] = pipeline
        return pipeline
    }

    /// A pipeline for a pass a drawer runs into its own texture before the
    /// stage's pass: any colour format, no depth buffer, and optionally
    /// adding to what is there instead of replacing it.
    func offscreenPipeline(file: String, vertex: String, fragment: String, color: MTLPixelFormat, additive: Bool = false) -> MTLRenderPipelineState? {
        let key = "\(file)/\(vertex)/\(fragment)/\(color.rawValue)/\(additive)"
        if let cached = renderPipelines[key] { return cached }
        guard let library = library(file) else { return nil }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: vertex)
        descriptor.fragmentFunction = library.makeFunction(name: fragment)
        descriptor.colorAttachments[0].pixelFormat = color
        if additive {
            descriptor.colorAttachments[0].isBlendingEnabled = true
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        }
        let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        renderPipelines[key] = pipeline
        return pipeline
    }

    func computePipeline(file: String, name: String) -> MTLComputePipelineState? {
        let key = "\(file)/\(name)"
        if let cached = computePipelines[key] { return cached }
        let pipeline = library(file)?.makeFunction(name: name).flatMap { try? device.makeComputePipelineState(function: $0) }
        computePipelines[key] = pipeline
        return pipeline
    }

    /// The side of the square mesh that draws a lattice of the given
    /// extents: the lattice itself up to a cap, so a finer lattice costs no
    /// more to draw.
    static func meshSize(for extents: [Int]) -> Int { min(extents.prefix(2).max() ?? 2, maxMesh) }

    /// Triangle indices of a square mesh, built once per mesh size.
    func mesh(_ size: Int) -> (buffer: MTLBuffer, count: Int) {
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
}
