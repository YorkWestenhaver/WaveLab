import Foundation
import Metal

/// Matches `PressureLevel` in Kernels/Water/Pressure.metal.
private struct PressureLevel {
    var shiftY: UInt32
    var maskX: UInt32
    var maskY: UInt32
    var colour: UInt32 = 0
    var scale: Float
    var omega: Float = 1
    var sweeps: UInt32 = 0
    var pad: UInt32 = 0
}

/// The pressure solve of an incompressible flow on a rank-2 lattice of
/// cells, some of them solid or open: geometric multigrid on the GPU.
///
/// Any grid method that needs a pressure uses this type. The caller owns a
/// byte per cell saying what the cell is (`Kind`), writes the flux out of
/// each fluid cell through its four faces into `rightHandSide`, encodes
/// `encodeSolve`, and takes `pressure[i] − pressure[n]` off the face between
/// cells i and n. Everything is in lattice units, so no cell size appears.
/// Neighbours wrap around the lattice; a wall is a row of solid cells. With
/// no open cell the pressure is fixed only up to a constant, and the
/// right-hand side must then sum to zero.
///
/// A solve starts from the pressure the last solve left, which is most of
/// why a fixed, small number of cycles is enough. A caller that makes more
/// than one kind of solve a step asks for one remembered pressure per kind
/// (`memories`) and names which one each solve uses.
///
/// Cost: one V(1,1) cycle is four half sweeps, a restriction and an
/// interpolation per level, about 3.5 passes over the finest level and 4.7
/// over all of them, O(N) for N cells. The coarsest level, at most 1024
/// cells, is solved in a single dispatch. Measured on an Apple M5 Max with
/// other simulations sharing the GPU (PressureSolverTests): 0.2 ms a cycle
/// on 1024 × 1024 and little less on smaller lattices, since a cycle is
/// some 25 dispatches, most of them small.
///
/// Residual, measured the same way for a uniform stream meeting a cylinder
/// in a tunnel, from a zero first guess: each of the first five cycles
/// divides the largest residual by about 3 and each later one by 1.5 to 2.
/// Ten cycles leave 5e-4 of it on 512 × 256 and 6e-3 on 1024 × 1024. On
/// noise the first cycle raises the largest residual before the rest bring
/// it down.
final class PressureSolver {
    /// What a cell is, as the byte the kernels read. Any value from `solid`
    /// up is solid, so a caller may tell its own kinds of solid apart.
    enum Kind {
        static let fluid: UInt8 = 0
        /// Held at zero pressure: an outflow, or air above a free surface.
        static let open: UInt8 = 1
        static let solid: UInt8 = 2
    }

    private struct Level {
        let extents: (x: Int, y: Int)
        var uniforms: PressureLevel
        let pressure: MTLBuffer
        let rightHandSide: MTLBuffer
        /// `PressureLinks` per cell: the cell's equation.
        let links: MTLBuffer
    }

    /// Cells the coarsest level may have: one threadgroup relaxes them all.
    private static let coarsestCells = 1024
    private static let coarsestSweeps: UInt32 = 48
    private static let coarsestOmega: Float = 1.9
    /// Stride of `PressureLinks` in Pressure.metal.
    private static let linkBytes = 8

    let shape: LatticeShape
    /// One float per cell and per memory: the solution of the last solve
    /// that used that memory, and the first guess of the next.
    let pressures: [MTLBuffer]
    /// One float per cell, written by the caller before `encodeSolve`.
    var rightHandSide: MTLBuffer { levels[0].rightHandSide }

    private let kinds: MTLBuffer
    private let finestLinks: MTLComputePipelineState
    private let coarsen: MTLComputePipelineState
    private let relax: MTLComputePipelineState
    private let restrict: MTLComputePipelineState
    private let prolong: MTLComputePipelineState
    private let coarsest: MTLComputePipelineState
    private let residualBlocks: MTLComputePipelineState
    private var levels: [Level] = []
    private let partials: MTLBuffer
    private let blockCount: Int

    /// `kinds` holds one `Kind` byte per cell of `shape`, x fastest. Call
    /// `encodeKindsChanged` once the kinds are written, and again whenever
    /// they change.
    init(context: GPUContext, shape: LatticeShape, kinds: MTLBuffer, memories: Int = 1) throws {
        precondition(shape.rank == 2, "The pressure solver runs on a rank-2 lattice")
        self.shape = shape
        self.kinds = kinds
        let library = try context.library(standalone: "Water/Pressure")
        finestLinks = try context.pipeline("pressure_links", in: library)
        coarsen = try context.pipeline("pressure_coarsen", in: library)
        relax = try context.pipeline("pressure_relax", in: library)
        restrict = try context.pipeline("pressure_restrict", in: library)
        prolong = try context.pipeline("pressure_prolong", in: library)
        coarsest = try context.pipeline("pressure_coarsest", in: library)
        residualBlocks = try context.pipeline("pressure_residual", in: library)

        let device = context.device
        func zeroed(_ bytes: Int) -> MTLBuffer {
            let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)!
            memset(buffer.contents(), 0, bytes)
            return buffer
        }
        pressures = (0..<memories).map { _ in zeroed(shape.totalCount * MemoryLayout<Float>.stride) }
        var extents = (x: shape.extents[0], y: shape.extents[1])
        while true {
            let count = extents.x * extents.y
            let floats = count * MemoryLayout<Float>.stride
            let pressure = levels.isEmpty ? pressures[0] : zeroed(floats)
            levels.append(Level(
                extents: extents,
                uniforms: PressureLevel(shiftY: UInt32(extents.x.trailingZeroBitCount), maskX: UInt32(extents.x - 1), maskY: UInt32(extents.y - 1),
                                        scale: 1 / Float(1 << levels.count)),
                pressure: pressure,
                rightHandSide: device.makeBuffer(length: floats, options: .storageModeShared)!,
                links: device.makeBuffer(length: count * Self.linkBytes, options: .storageModeShared)!))
            if count <= Self.coarsestCells { break }
            precondition(min(extents.x, extents.y) > 2, "The lattice is too thin to coarsen to \(Self.coarsestCells) cells")
            extents = (extents.x / 2, extents.y / 2)
        }
        precondition(levels.count <= 8, "A face weight is a byte: at most 2^7 fine faces")
        precondition(levels.last!.extents.x * levels.last!.extents.y / 2 <= coarsest.maxTotalThreadsPerThreadgroup)
        blockCount = (shape.totalCount + 255) / 256
        partials = device.makeBuffer(length: blockCount * MemoryLayout<Float>.stride, options: .storageModeShared)!
    }

    /// Forgets every remembered pressure, for a fresh initial state.
    func reset() {
        for pressure in pressures { memset(pressure.contents(), 0, pressure.length) }
    }

    // MARK: - Encoding

    private func dispatch(_ encoder: MTLComputeCommandEncoder, width: Int, height: Int) {
        let groupWidth = min(width, 32)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: groupWidth, height: min(height, max(1, 256 / groupWidth)), depth: 1))
    }

    private func bind(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, level index: Int, memory: Int, colour: UInt32 = 0) {
        let level = levels[index]
        var uniforms = level.uniforms
        uniforms.colour = colour
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(index == 0 ? pressures[memory] : level.pressure, offset: 0, index: 0)
        encoder.setBuffer(level.rightHandSide, offset: 0, index: 1)
        encoder.setBuffer(level.links, offset: 0, index: 2)
        encoder.setBytes(&uniforms, length: MemoryLayout<PressureLevel>.stride, index: 3)
    }

    /// Rebuilds every level's equations from the caller's kinds.
    func encodeKindsChanged(_ encoder: MTLComputeCommandEncoder) {
        for (index, level) in levels.enumerated() {
            var source = levels[max(index - 1, 0)].uniforms
            encoder.setComputePipelineState(index == 0 ? finestLinks : coarsen)
            encoder.setBuffer(index == 0 ? kinds : levels[index - 1].links, offset: 0, index: 0)
            encoder.setBuffer(level.links, offset: 0, index: 1)
            encoder.setBytes(&source, length: MemoryLayout<PressureLevel>.stride, index: 3)
            dispatch(encoder, width: level.extents.x, height: level.extents.y)
        }
    }

    /// A red sweep, then a black one. `pressure_restrict` relies on the
    /// black sweep coming last.
    private func encodeSweeps(_ encoder: MTLComputeCommandEncoder, level index: Int, memory: Int) {
        for colour in 0..<2 {
            bind(encoder, relax, level: index, memory: memory, colour: UInt32(colour))
            dispatch(encoder, width: levels[index].extents.x / 2, height: levels[index].extents.y)
        }
    }

    /// `cycles` V(1,1) cycles on the current right-hand side, starting from
    /// the pressure the last solve left in `memory`.
    func encodeSolve(_ encoder: MTLComputeCommandEncoder, cycles: Int, memory: Int = 0) {
        let last = levels.count - 1
        for _ in 0..<cycles {
            for index in 0..<last {
                encodeSweeps(encoder, level: index, memory: memory)
                bind(encoder, restrict, level: index, memory: memory)
                encoder.setBuffer(levels[index + 1].rightHandSide, offset: 0, index: 4)
                encoder.setBuffer(levels[index + 1].pressure, offset: 0, index: 5)
                dispatch(encoder, width: levels[index + 1].extents.x, height: levels[index + 1].extents.y)
            }

            let bottom = levels[last]
            var uniforms = bottom.uniforms
            uniforms.omega = Self.coarsestOmega
            uniforms.sweeps = Self.coarsestSweeps
            bind(encoder, coarsest, level: last, memory: memory)
            encoder.setBytes(&uniforms, length: MemoryLayout<PressureLevel>.stride, index: 3)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: bottom.extents.x * bottom.extents.y / 2, height: 1, depth: 1))

            for index in stride(from: last - 1, through: 0, by: -1) {
                bind(encoder, prolong, level: index, memory: memory)
                encoder.setBuffer(levels[index + 1].pressure, offset: 0, index: 4)
                encoder.setBuffer(levels[index + 1].links, offset: 0, index: 5)
                dispatch(encoder, width: levels[index].extents.x, height: levels[index].extents.y)
                encodeSweeps(encoder, level: index, memory: memory)
            }
        }
    }

    /// Encodes the measurement `residual` reads.
    func encodeResidual(_ encoder: MTLComputeCommandEncoder, memory: Int = 0) {
        bind(encoder, residualBlocks, level: 0, memory: memory)
        encoder.setBuffer(partials, offset: 0, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// The largest |b − A p| over the fluid cells, as of the last
    /// `encodeResidual` to have completed.
    var residual: Float {
        let blocks = UnsafeBufferPointer(start: partials.contents().bindMemory(to: Float.self, capacity: blockCount), count: blockCount)
        return blocks.max() ?? 0
    }
}
