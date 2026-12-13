import Foundation
import Metal
import simd

/// Matches `SWParams` in Kernels/Water/ShallowWater.metal.
private struct ShallowWaterUniforms {
    var size: SIMD2<UInt32>
    var cell: SIMD2<Float>
    var gravity = Float(ShallowWaterMethod.gravity)
    var dt: Float = 0
    var blend: Float = 0
    var drag: Float = 0
    var dry4: Float
    var foamKeep: Float = 1
    var scenario: UInt32
    var depth: Float
    var height: Float
    var slope: Float
    var pad = SIMD2<Float>(repeating: 0)
    var hump = SIMD4<Float>(repeating: 0)
}

/// The state and GPU passes of `ShallowWaterMethod`.
///
/// A step is two passes over the cells, one per Runge-Kutta stage. Each reads
/// a cell's five-by-five cross of neighbours and writes the cell, so a step
/// is O(N) in the number of cells N, moves 80 bytes per cell and does nothing
/// on the CPU. The step is bounded by the Courant condition,
/// dt ≤ `courant` Δx / s with s the greatest wave speed, so a display frame
/// takes about s / (60 `courant` Δx) steps: 7 at 512² and 13 at 1024² for
/// the dam break. On an M5 Max a step costs about 0.05 ms at 512² and 0.2 ms
/// at 1024².
///
/// A frame adds one pass that packs the picture and reduces the sums in
/// blocks of 256 cells. The CPU then reads the block sums, N / 256 of them,
/// and one row of the state for the profile.
final class ShallowWaterSolver: WaterSolver {
    /// Fraction of a cell the fastest wave may cross in a step. The scheme
    /// keeps the depth non-negative up to 1/4; the rest is room for the flow
    /// to speed up within a frame, whose step is fixed at its start.
    static let courant = 0.2
    private static let blockSize = 256
    /// Seconds over which foam fades to 1/e.
    private static let foamLife = 0.6
    /// Most points a profile curve carries.
    private static let profilePoints = 512

    /// The kernel file's numbering of the scenarios.
    private static let setups: [WaterScenario: UInt32] = [.damBreak: 0, .bore: 1, .drop: 2, .beach: 3, .island: 4, .tsunami: 5]

    private let context: GPUContext
    private let stage: MTLComputePipelineState
    private let measure: MTLComputePipelineState
    private let seed: MTLComputePipelineState
    private let addHump: MTLComputePipelineState

    private var shape: LatticeShape?
    private var scenario = WaterScenario.damBreak
    private var parameters = ParameterValues(defaultsOf: ShallowWaterMethod())
    /// (w, h u, h v, b) per cell: the surface level, the momentum and the bed.
    private var state: MTLBuffer!
    /// The same after the first Runge-Kutta stage.
    private var midway: MTLBuffer!
    /// The bed alone, one float per cell: the picture's second buffer.
    private var bed: MTLBuffer!
    private var surface: MTLBuffer!
    private var partials: MTLBuffer!
    private var blockCount = 1

    /// The greatest wave speed at the last measurement, metres per second.
    private var waveSpeed = 0.0
    /// Simulated seconds since `configure`, and since the last picture.
    private var elapsed = 0.0
    private var sincePicture = 0.0
    /// The exact solution the profile shows beside the dam break, while it holds.
    private var exact: DamBreak?

    init(context: GPUContext) throws {
        self.context = context
        // Compiled without the compiler's fast-math rewrites, so that the two
        // cells sharing a face compute the same flux through it to the last
        // bit and a mirrored flow is the mirror image of the flow.
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try context.device.makeLibrary(source: try context.source(named: "Water/ShallowWater"), options: options)
        stage = try context.pipeline("sw_stage", in: library)
        measure = try context.pipeline("sw_measure", in: library)
        seed = try context.pipeline("sw_seed", in: library)
        addHump = try context.pipeline("sw_add_hump", in: library)
    }

    var stableStep: Double {
        guard let shape, waveSpeed > 0 else { return .infinity }
        return Self.courant * Double(min(shape.dx(axis: 0), shape.dx(axis: 1))) / waveSpeed
    }

    var picture: WaterPicture {
        let lengths = shape?.lengths ?? [1, 1]
        return WaterPicture(view: .surface, buffers: [surface, bed],
                            scalars: [lengths[0], lengths[1], Float(max(parameters["height"], 0.25)), Float(parameters["depth"])])
    }

    // MARK: - Setup

    func configure(parameters newParameters: ParameterValues, shape newShape: LatticeShape, scenario newScenario: WaterScenario) throws {
        precondition(Self.setups[newScenario] != nil, "Shallow water has no \(newScenario.id) scenario")
        parameters = newParameters
        scenario = newScenario
        if shape != newShape { allocate(newShape) }
        elapsed = 0
        sincePicture = 0
        exact = scenario == .damBreak && parameters["slope"] == 0
            ? DamBreak(left: parameters["depth"] + parameters["height"], right: parameters["depth"]) : nil

        let commands = context.queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!
        var u = uniforms()
        encoder.setComputePipelineState(seed)
        encoder.setBuffer(state, offset: 0, index: 0)
        encoder.setBuffer(bed, offset: 0, index: 1)
        encoder.setBuffer(surface, offset: 0, index: 2)
        encoder.setBytes(&u, length: MemoryLayout<ShallowWaterUniforms>.stride, index: 4)
        dispatchCells(encoder, seed)
        encoder.endEncoding()
        commands.commit()
    }

    private func allocate(_ newShape: LatticeShape) {
        precondition(newShape.rank == 2, "Shallow water runs on a rank-2 grid")
        shape = newShape
        let device = context.device
        let n = newShape.totalCount
        let cellBytes = n * MemoryLayout<SIMD4<Float>>.stride
        state = device.makeBuffer(length: cellBytes, options: .storageModeShared)!
        midway = device.makeBuffer(length: cellBytes, options: .storageModeShared)!
        surface = device.makeBuffer(length: cellBytes, options: .storageModeShared)!
        bed = device.makeBuffer(length: n * MemoryLayout<Float>.stride, options: .storageModeShared)!
        blockCount = (n + Self.blockSize - 1) / Self.blockSize
        partials = device.makeBuffer(length: blockCount * 2 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
    }

    func setParameters(_ newParameters: ParameterValues) {
        parameters = newParameters
    }

    private func uniforms() -> ShallowWaterUniforms {
        guard let shape else { preconditionFailure("configure comes first") }
        let cell = SIMD2(shape.dx(axis: 0), shape.dx(axis: 1))
        // Velocities are damped in water thinner than a hundredth of a cell.
        let dry = max(0.01 * min(cell.x, cell.y), 1e-3)
        return ShallowWaterUniforms(
            size: SIMD2(UInt32(shape.extents[0]), UInt32(shape.extents[1])),
            cell: cell,
            dry4: dry * dry * dry * dry,
            scenario: Self.setups[scenario]!,
            depth: Float(parameters["depth"]),
            height: Float(parameters["height"]),
            slope: Float(parameters["slope"])
        )
    }

    // MARK: - Encoding

    private func dispatchCells(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState) {
        guard let shape else { return }
        let width = pipeline.threadExecutionWidth
        encoder.dispatchThreads(MTLSize(width: shape.extents[0], height: shape.extents[1], depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: pipeline.maxTotalThreadsPerThreadgroup / width, depth: 1))
    }

    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer) {
        guard let shape, let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        // A firm tap raises a hump a tenth of the release height or of the depth, whichever is larger.
        u.hump = SIMD4(disturbance.position.x, disturbance.position.y, max(disturbance.radius, 2 * shape.dx(axis: 0)),
                       disturbance.strength * 0.1 * Float(max(parameters["height"], parameters["depth"])))
        encoder.setComputePipelineState(addHump)
        encoder.setBuffer(state, offset: 0, index: 0)
        encoder.setBytes(&u, length: MemoryLayout<ShallowWaterUniforms>.stride, index: 4)
        dispatchCells(encoder, addHump)
        encoder.endEncoding()
    }

    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer) {
        guard shape != nil, let encoder = commands.makeComputeCommandEncoder() else { return }
        let bytes = MemoryLayout<ShallowWaterUniforms>.stride
        var first = uniforms()
        first.dt = Float(dt)
        var second = first
        second.blend = 0.5
        let roughness = parameters["friction"]
        second.drag = Float(ShallowWaterMethod.gravity * roughness * roughness)

        encoder.setComputePipelineState(stage)
        encoder.setBuffer(state, offset: 0, index: 2)
        for _ in 0..<steps {
            encoder.setBuffer(state, offset: 0, index: 0)
            encoder.setBuffer(midway, offset: 0, index: 1)
            encoder.setBytes(&first, length: bytes, index: 4)
            dispatchCells(encoder, stage)
            encoder.setBuffer(midway, offset: 0, index: 0)
            encoder.setBuffer(state, offset: 0, index: 1)
            encoder.setBytes(&second, length: bytes, index: 4)
            dispatchCells(encoder, stage)
        }
        encoder.endEncoding()
        elapsed += Double(steps) * dt
        sincePicture += Double(steps) * dt
    }

    func encodeMeasurement(commands: MTLCommandBuffer) {
        guard shape != nil, let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        u.foamKeep = Float(exp(-sincePicture / Self.foamLife))
        sincePicture = 0
        encoder.setComputePipelineState(measure)
        encoder.setBuffer(state, offset: 0, index: 0)
        encoder.setBuffer(surface, offset: 0, index: 2)
        encoder.setBuffer(partials, offset: 0, index: 3)
        encoder.setBytes(&u, length: MemoryLayout<ShallowWaterUniforms>.stride, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: Self.blockSize, height: 1, depth: 1))
        encoder.endEncoding()
    }

    // MARK: - Reading back

    func readMeasurement() -> WaterMeasurement {
        guard let shape else { return WaterMeasurement(values: [0, 0, 0, 0]) }
        let blocks = partials.contents().bindMemory(to: SIMD4<Float>.self, capacity: 2 * blockCount)
        var sums = SIMD3<Double>(repeating: 0)
        var speed: Float = 0
        var peaks = SIMD2<Float>(repeating: 0)
        for b in 0..<blockCount {
            let s = blocks[2 * b], p = blocks[2 * b + 1]
            sums += SIMD3(Double(s.x), Double(s.y), Double(s.z))
            speed = max(speed, s.w)
            peaks = simd_max(peaks, SIMD2(p.x, p.y))
        }
        let cells = Double(shape.totalCount)
        let finite = sums.x.isFinite && sums.y.isFinite && sums.z.isFinite && speed.isFinite
        if finite { waveSpeed = Double(speed) }

        let row = centreline(shape)
        var readouts = [WaterReadout(latex: #"h_{\max}"#, value: Double(peaks.x), format: "%.2f m"),
                        WaterReadout(latex: #"|\mathbf{u}|_{\max}"#, value: Double(peaks.y), format: "%.2f m/s")]
        if scenario == .damBreak || scenario == .bore {
            readouts.append(WaterReadout(latex: "x_f", value: row.front, format: "%.1f m"))
        }
        let kinetic = sums.y / cells, potential = sums.z / cells
        return WaterMeasurement(values: [kinetic, potential, kinetic + potential, sums.x / cells / Double(shape.lengths[0])], readouts: readouts,
                                profile: row.profile, failure: finite ? nil : "The water is no longer finite.")
    }

    /// The surface and the bed along the row through the middle of the box,
    /// beside the exact dam break while that holds, and how far along the
    /// row the released water has reached.
    private func centreline(_ shape: LatticeShape) -> (profile: WaterProfile, front: Double) {
        let nx = shape.extents[0]
        let first = (shape.extents[1] / 2) * nx
        let cells = state.contents().bindMemory(to: SIMD4<Float>.self, capacity: shape.totalCount) + first
        let dx = Double(shape.dx(axis: 0)), half = 0.5 * Double(shape.lengths[0])

        let raised = Float(0.02 * parameters["height"])
        let reach = (0..<nx).last { cells[$0].x - max(cells[$0].w, 0) > raised }
        let front = reach.map { Double($0 + 1) * dx - half } ?? 0

        let spacing = max(1, nx / Self.profilePoints)
        let columns = stride(from: spacing / 2, to: nx, by: spacing)
        var curves = [WaterProfile.Curve(latex: "b", values: columns.map { cells[$0].w }, role: .other)]
        if let exact, parameters["friction"] == 0, elapsed <= exact.validity(upstream: half, downstream: half) {
            let depth = parameters["depth"]
            curves.append(WaterProfile.Curve(latex: #"\eta_{\mathrm{exact}}"#, values: columns.map { column in
                let x = (Double(column) + 0.5) * dx - half
                return Float(exact.depth(xi: elapsed > 0 ? x / elapsed : (x < 0 ? -.infinity : .infinity)) - depth)
            }, role: .potential))
        }
        curves.append(WaterProfile.Curve(latex: #"\eta"#, values: columns.map { cells[$0].x }, role: .total))
        return (WaterProfile(title: "SURFACE AND BED ALONG THE CENTRELINE", curves: curves), front)
    }
}
