import Foundation
import simd

/// A periodic lattice of rank 1 to 4. Every axis extent is a power of two, so
/// a site's coordinate along an axis is a shift and a mask of its flat index.
public struct LatticeShape: Equatable, Hashable, Sendable {
    public static let maxRank = 4
    public static let maxAxisExtent = 2048

    public let extents: [Int]
    public let lengths: [Float]
    public let log2Extents: [Int]
    /// Bit offset of each axis in the flat index.
    public let shifts: [Int]
    public let totalCount: Int

    public var rank: Int { extents.count }
    public var domainVolume: Double { lengths.reduce(1.0) { $0 * Double($1) } }
    public var cellVolume: Double { domainVolume / Double(totalCount) }

    public init(extents: [Int], lengths: [Float]) {
        precondition(!extents.isEmpty && extents.count <= Self.maxRank, "Rank must be 1...\(Self.maxRank)")
        precondition(extents.count == lengths.count, "One length per axis")
        var shifts: [Int] = []
        var logs: [Int] = []
        var offset = 0
        for n in extents {
            precondition(n >= 2 && n <= Self.maxAxisExtent && (n & (n - 1)) == 0,
                         "Axis extent \(n) must be a power of two in 2...\(Self.maxAxisExtent)")
            shifts.append(offset)
            logs.append(n.trailingZeroBitCount)
            offset += n.trailingZeroBitCount
        }
        precondition(offset <= 26, "Lattice too large")
        self.extents = extents
        self.lengths = lengths
        self.shifts = shifts
        self.log2Extents = logs
        self.totalCount = 1 << offset
    }

    /// Box length per axis for each dimension. Fixed, so changing the grid
    /// size refines the same physical problem.
    public static func boxLength(dimension: Int) -> Float {
        switch dimension {
        case 1: return 8 * .pi
        case 2: return 6 * .pi
        case 3: return 4 * .pi
        default: return 3 * .pi
        }
    }

    /// Points per axis offered for each dimension, smallest first.
    public static func resolutions(dimension: Int) -> [Int] {
        switch dimension {
        case 1: return [256, 512, 1024, 2048]
        case 2: return [128, 256, 512, 1024]
        case 3: return [64, 128, 256]
        default: return [16, 32, 64]
        }
    }

    public static func defaultResolution(dimension: Int) -> Int {
        switch dimension {
        case 1: return 512
        case 2: return 256
        case 3: return 64
        default: return 32
        }
    }

    public static func standard(dimension: Int, resolution: Int? = nil) -> LatticeShape {
        let rank = min(max(dimension, 1), maxRank)
        let n = resolution ?? defaultResolution(dimension: rank)
        let length = boxLength(dimension: rank)
        return LatticeShape(extents: Array(repeating: n, count: rank), lengths: Array(repeating: length, count: rank))
    }

    public func dx(axis: Int) -> Float { lengths[axis] / Float(extents[axis]) }
    public func dk(axis: Int) -> Float { 2 * .pi / lengths[axis] }

    /// Coordinate in [-L/2, L/2).
    public func coordinate(axis: Int, index: Int) -> Float {
        (Float(index) / Float(extents[axis]) - 0.5) * lengths[axis]
    }

    /// Signed wavenumber of FFT bin `index`.
    public func wavenumber(axis: Int, index: Int) -> Float {
        let n = extents[axis]
        return Float(index < n / 2 ? index : index - n) * dk(axis: axis)
    }

    public func axisIndex(flat: Int, axis: Int) -> Int {
        (flat >> shifts[axis]) & (extents[axis] - 1)
    }

    var uniforms: LatticeUniforms {
        var u = LatticeUniforms(rank: UInt32(rank), total: UInt32(totalCount))
        for d in 0..<rank {
            u.shift[d] = UInt32(shifts[d])
            u.mask[d] = UInt32(extents[d] - 1)
            u.length[d] = lengths[d]
        }
        return u
    }
}

/// Matches `WLLattice` in Kernels.metal.
struct LatticeUniforms {
    var rank: UInt32
    var total: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var shift = SIMD4<UInt32>(repeating: 0)
    var mask = SIMD4<UInt32>(repeating: 0)
    var length = SIMD4<Float>(repeating: 1)
}
