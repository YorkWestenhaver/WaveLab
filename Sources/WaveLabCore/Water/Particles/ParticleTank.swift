import Foundation
import simd

/// The lattice particles start on: hexagonal in a slice, face-centred cubic
/// in a tank. Both are close packings, so water at rest stays where it is put.
struct ParticleLattice {
    let dimension: Int
    /// Side of the square or cube of water one particle stands for.
    let spacing: Float

    /// Distance between neighbours along a row, and between rows.
    private var pitch: SIMD3<Float> {
        if dimension == 2 {
            let a = spacing * (2 / Float(3).squareRoot()).squareRoot()
            return SIMD3(a, a * Float(3).squareRoot() / 2, 1)
        }
        // Every other site of a cubic lattice.
        return SIMD3(repeating: spacing / Float(cbrt(2.0)))
    }

    /// The lattice point with these indices, from the lattice's anchor, or nil
    /// when the indices name no point.
    private func point(_ i: Int, _ j: Int, _ k: Int, pitch: SIMD3<Float>) -> SIMD3<Float>? {
        if dimension == 2 {
            return SIMD3((Float(i) + 0.25 + 0.5 * Float(j & 1)) * pitch.x, (Float(j) + 0.5) * pitch.y, 0)
        }
        return (i + j + k) & 1 == 0 ? (SIMD3(Float(i), Float(j), Float(k)) + 0.5) * pitch : nil
    }

    /// Calls `body` with every lattice point in the box from `lo` up to
    /// `hi`. The lattice is anchored at `origin`. O(points in the box).
    func forEachPoint(from lo: SIMD3<Float>, to hi: SIMD3<Float>, origin: SIMD3<Float>, _ body: (SIMD3<Float>) -> Void) {
        let pitch = pitch
        func range(_ axis: Int) -> ClosedRange<Int> {
            Int(((lo[axis] - origin[axis]) / pitch[axis]).rounded(.down)) - 1 ... Int(((hi[axis] - origin[axis]) / pitch[axis]).rounded(.up))
        }
        for k in dimension == 2 ? 0...0 : range(2) {
            for j in range(1) {
                for i in range(0) {
                    guard let offset = point(i, j, k, pitch: pitch) else { continue }
                    let point = origin + offset
                    if (0..<dimension).allSatisfy({ point[$0] >= lo[$0] && point[$0] < hi[$0] }) { body(point) }
                }
            }
        }
    }

    /// Sums over one particle's neighbours on the lattice within `radius`,
    /// with q the distance over the radius: the poly6 shape (1 − q²)³, itself
    /// included, and the square of the spiky gradient's shape, (1 − q)⁴.
    func restSums(radius: Float) -> (poly: Double, spikySquares: Double) {
        let centre = point(0, 0, 0, pitch: pitch)!
        var poly = 0.0, squares = 0.0
        forEachPoint(from: centre - radius, to: centre + radius, origin: .zero) { point in
            let q = Double(simd_distance(point, centre) / radius)
            guard q < 1 else { return }
            poly += pow(1 - q * q, 3)
            squares += q > 1e-6 ? pow(1 - q, 4) : 0
        }
        return (poly, squares)
    }
}

/// A body of water in a scenario's starting state: the part of a box that `contains` keeps.
struct WaterBody {
    var lo: SIMD3<Float>
    var hi: SIMD3<Float>
    var contains: (SIMD3<Float>) -> Bool = { _ in true }
}

/// The tank the particles live in and how the scenarios fill it.
///
/// A box centred on the origin: x along it, y up, and in three dimensions z
/// across. It is twice as long as it is tall or deep. Every scenario starts
/// with one eighth of it full of water, so the particle count belongs to the
/// resolution and not to the scenario.
struct ParticleTank {
    static let waterShare: Float = 1.0 / 8.0
    /// Smoothing radius over rest spacing.
    static func reach(dimension: Int) -> Float { dimension == 2 ? 2.4 : 2.0 }

    let dimension: Int
    let lo: SIMD3<Float>
    let hi: SIMD3<Float>
    let lattice: ParticleLattice
    let smoothing: Float

    /// `shape` is the tank at one site per rest spacing; see `ParticleFluidMethod.lattice`.
    init(shape: LatticeShape) {
        dimension = shape.rank
        let half = 0.5 * SIMD3(shape.lengths[0], shape.lengths[1], shape.rank == 3 ? shape.lengths[2] : 0)
        lo = -half
        hi = half
        lattice = ParticleLattice(dimension: shape.rank, spacing: shape.dx(axis: 0))
        smoothing = Self.reach(dimension: shape.rank) * lattice.spacing
    }

    var length: Float { hi.x - lo.x }
    var height: Float { hi.y - lo.y }
    /// Depth of the water once it has come to rest.
    var restLevel: Float { Self.waterShare * height }

    /// Width of the dam-break column. It is twice as tall as wide, the
    /// proportion Martin and Moyce (1952) call n² = 2.
    var damWidth: Float { length / (4 * Float(2).squareRoot()) }
    /// Radius of the blob of the drop scenario.
    var blobRadius: Float { (dimension == 2 ? 0.075 : 0.09) * length }
    /// How far the blob falls before it meets the pool.
    var blobFall: Float { 0.2 * length }
    /// Depth of the pool the blob falls into: the rest of the water.
    var poolDepth: Float {
        let r = blobRadius
        return dimension == 2 ? restLevel - .pi * r * r / length : restLevel - 4 / 3 * .pi * r * r * r / (length * (hi.z - lo.z))
    }
    /// Where the blob's centre starts.
    var blobCentre: SIMD3<Float> { SIMD3(0, lo.y + poolDepth + blobFall + blobRadius, 0) }

    func bodies(_ scenario: WaterScenario) -> [WaterBody] {
        func column(from x0: Float, to x1: Float, height: Float) -> WaterBody {
            WaterBody(lo: SIMD3(x0, lo.y, lo.z), hi: SIMD3(x1, lo.y + height, hi.z))
        }
        switch scenario {
        case .drop:
            let centre = blobCentre, radius = blobRadius
            return [column(from: lo.x, to: hi.x, height: poolDepth),
                    WaterBody(lo: centre - radius, hi: centre + radius, contains: { simd_distance_squared($0, centre) < radius * radius })]
        case .slosh:
            // A tilted surface over the same amount of water.
            let floor = lo.y, mean = restLevel, half = 0.5 * length
            var body = column(from: lo.x, to: hi.x, height: 1.85 * mean)
            body.contains = { $0.y - floor < mean * (1 - 0.85 * $0.x / half) }
            return [body]
        case .fountain:
            return [column(from: lo.x, to: hi.x, height: restLevel)]
        case .doubleDam:
            return [column(from: lo.x, to: lo.x + length / 8, height: 0.32 * length),
                    column(from: hi.x - length / 8, to: hi.x, height: 0.18 * length)]
        default:
            return [column(from: lo.x, to: lo.x + damWidth, height: 2 * damWidth)]
        }
    }

    /// Where the particles of a scenario start, at rest. O(particles), on
    /// the CPU, once per reset.
    func fill(_ scenario: WaterScenario) -> [SIMD4<Float>] {
        var positions: [SIMD4<Float>] = []
        for body in bodies(scenario) {
            lattice.forEachPoint(from: simd_max(body.lo, lo), to: simd_min(body.hi, hi), origin: lo) { point in
                if body.contains(point) { positions.append(SIMD4(point, 0)) }
            }
        }
        return positions
    }
}
