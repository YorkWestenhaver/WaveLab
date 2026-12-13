import Foundation
import Metal
import simd

/// Matches `CellGrid` in Kernels/CellIndex.metal.
struct CellGridUniforms {
    /// xyz: the box's lowest corner; w: cells per unit length.
    var origin: SIMD4<Float>
    /// Cells along x, y and z; w: their product.
    var dims: SIMD4<UInt32>
}

/// The compute pipelines of the cell index, as compiled into one client's library.
struct CellIndexKernels {
    static let kernelFile = "CellIndex"

    let scanBlocks: MTLComputePipelineState
    let scanTop: MTLComputePipelineState
    let scanFinish: MTLComputePipelineState

    init(context: GPUContext, library: MTLLibrary) throws {
        scanBlocks = try context.pipeline("cell_scan_blocks", in: library)
        scanTop = try context.pipeline("cell_scan_top", in: library)
        scanFinish = try context.pipeline("cell_scan_finish", in: library)
    }
}

/// A uniform grid of cells over a box and, for points sorted by cell, where
/// each cell's run starts: the neighbour search of a particle method.
///
/// The client's own kernels count the points and move them into sorted order
/// with the functions of Kernels/CellIndex.metal; `encodeScan` runs between
/// the two. A rebuild costs O(points + cells) and nothing on the CPU.
final class CellIndex {
    private static let blockSize = 256   // CELL_BLOCK in CellIndex.metal
    private static let topSize = 1024    // CELL_TOP

    let uniforms: CellGridUniforms
    /// One count per cell. Zero except between a client's count and claim passes.
    let counts: MTLBuffer
    /// Where each cell's run starts in the sorted points, and after the last cell their total.
    let starts: MTLBuffer

    private let kernels: CellIndexKernels
    private let blocks: MTLBuffer
    private let cellCount: Int
    private let blockCount: Int

    /// Covers the box from `origin` over `lengths` with cubic cells at least
    /// `cellSize` wide. A zero length gives a grid one cell deep along that axis.
    init(device: MTLDevice, kernels: CellIndexKernels, origin: SIMD3<Float>, lengths: SIMD3<Float>, cellSize: Float) {
        // The widest axis sets the cell, so every axis has cells at least `cellSize` wide.
        let across = max(1, Int(lengths.max() / cellSize))
        let cell = lengths.max() / Float(across)
        let dims = (0..<3).map { max(1, Int((lengths[$0] / cell).rounded(.up))) }
        cellCount = dims[0] * dims[1] * dims[2]
        blockCount = (cellCount + Self.blockSize - 1) / Self.blockSize
        uniforms = CellGridUniforms(origin: SIMD4(origin, 1 / cell),
                                    dims: SIMD4(UInt32(dims[0]), UInt32(dims[1]), UInt32(dims[2]), UInt32(cellCount)))
        self.kernels = kernels
        let word = MemoryLayout<UInt32>.stride
        counts = device.makeBuffer(length: cellCount * word, options: .storageModeShared)!
        memset(counts.contents(), 0, counts.length)
        starts = device.makeBuffer(length: (cellCount + 1) * word, options: .storageModeShared)!
        blocks = device.makeBuffer(length: blockCount * word, options: .storageModeShared)!
    }

    /// Turns the counts into starts. Encode after the pass that counts and
    /// before the pass that claims.
    func encodeScan(_ encoder: MTLComputeCommandEncoder) {
        var grid = uniforms
        encoder.setBuffer(counts, offset: 0, index: 0)
        encoder.setBuffer(starts, offset: 0, index: 1)
        encoder.setBuffer(blocks, offset: 0, index: 2)
        encoder.setBytes(&grid, length: MemoryLayout<CellGridUniforms>.stride, index: 3)
        encoder.setComputePipelineState(kernels.scanBlocks)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: Self.blockSize, height: 1, depth: 1))
        encoder.setComputePipelineState(kernels.scanTop)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: Self.topSize, height: 1, depth: 1))
        encoder.setComputePipelineState(kernels.scanFinish)
        encoder.dispatchThreads(MTLSize(width: cellCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, kernels.scanFinish.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
}
