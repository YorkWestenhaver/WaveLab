import Foundation
import Metal
import simd

/// Matches `PBFParams` in Kernels/Water/Particles.metal.
private struct ParticleUniforms {
    var lo: SIMD4<Float>
    var hi: SIMD4<Float>
    var gravity: SIMD4<Float>
    var jet: SIMD4<Float>
    var count: UInt32
    var dimension: UInt32
    var poly: Float
    var spiky: Float
    var epsilon: Float
    var relax: Float
    var tensile: Float
    var tensileNorm: Float
    var wallScale: Float
    var wallPower: Float
    var xsph: Float
    var margin: Float
    var maxSpeed: Float
    var jetSpeed: Float
    var pad: (Float, Float) = (0, 0)
}

/// Matches `PBFPush` in Kernels/Water/Particles.metal.
private struct ParticlePush {
    var centre: SIMD4<Float>
    var velocity = SIMD4<Float>(repeating: 0)
    var burst = SIMD4<Float>(repeating: 0)
}

/// The state and GPU passes of `ParticleFluidMethod`.
///
/// Cost of one step with N particles, n constraint passes and a search grid
/// of M cells (M is of the order of N): two light passes over the particles
/// and three over the cells to sort the particles into cells, then 2n passes
/// that each visit a particle's neighbours, about 50 candidates in a slice.
/// O(n N) on the GPU; the CPU encodes a fixed number of passes per step and
/// reads N / 256 partial sums once per frame. The step is fixed by
/// `stableStep` and shrinks with the particle spacing, so a frame takes a
/// number of steps that grows as the square root of N: 27 at 65 536
/// particles in the default tank. Measured with `testWaterFrameCost` on an
/// Apple M5 Max whose GPU other jobs were also using: 1.9 ms a frame at
/// 65 536 particles and 12 ms at 262 144 (0.07 and 0.23 ms a step) in the
/// quieter runs, 5.2 and 26 ms in the busiest.
final class ParticleFluidSolver: WaterSolver {
    static let profileBins = 128            // PBF_PROFILE_BINS
    private static let profileLevels: Float = 65535   // PBF_PROFILE_LEVELS
    private static let blockSize = 256

    /// The fastest particle moves at most this share of the smoothing radius per step.
    private static let courant = 1.0
    /// g H dt² / (n h²), which sets the step; see `stableStep`.
    private static let squeeze = 0.03
    /// What the Newton step of the multiplier is divided by. Every particle
    /// takes its step at the same time as its neighbours, so a full step
    /// overshoots: measured on the dam break, 1 gains energy without bound
    /// and 1.5 and above do not.
    private static let relaxation: Float = 2
    /// k of the tensile correction, as a share of the multiplier of a particle at twice rest density.
    private static let tensileStrength: Float = 0.02
    /// Δq of the tensile correction over the smoothing radius.
    private static let tensileReach = 0.2

    private let context: GPUContext
    private let cellKernels: CellIndexKernels
    private let predict: MTLComputePipelineState
    private let sort: MTLComputePipelineState
    private let lambda: MTLComputePipelineState
    private let delta: MTLComputePipelineState
    private let finish: MTLComputePipelineState
    private let push: MTLComputePipelineState
    private let profileClear: MTLComputePipelineState
    private let measure: MTLComputePipelineState

    private var parameters = ParameterValues(defaultsOf: ParticleFluidMethod())
    private var tank: ParticleTank?
    private var scenario = WaterScenario.damBreak
    private(set) var index: CellIndex!
    private var count = 0
    private var blockCount = 0
    /// Rest-lattice kernel constants; see `calibrate`.
    private var poly: Float = 0
    private var spiky: Float = 0
    private var restGradient: Float = 0

    // One float4 per particle, in the cell order of the latest step.
    private var position: MTLBuffer!
    private var velocity: MTLBuffer!
    // The state a step starts from, sorted into that step's cell order.
    private var sortedPosition: MTLBuffer!
    private var sortedVelocity: MTLBuffer!
    /// Where each particle is being moved to.
    private var predicted: MTLBuffer!
    /// The same with, in w, the multiplier the next move applies.
    private var solved: MTLBuffer!
    /// The sum of each particle's multipliers over the passes of a step.
    private var multiplier: MTLBuffer!
    private var cells: MTLBuffer!
    private var density: MTLBuffer!
    private var partials: MTLBuffer!
    private let profile: MTLBuffer

    private var time = 0.0
    private var fastest = 0.0
    /// Height of the body of water above the floor along the tank, as last measured.
    private var surface = [Float](repeating: 0, count: ParticleFluidSolver.profileBins)

    init(context: GPUContext) throws {
        self.context = context
        let library = try context.library(files: [CellIndexKernels.kernelFile, "Water/Particles"])
        cellKernels = try CellIndexKernels(context: context, library: library)
        predict = try context.pipeline("pbf_predict", in: library)
        sort = try context.pipeline("pbf_sort", in: library)
        lambda = try context.pipeline("pbf_lambda", in: library)
        delta = try context.pipeline("pbf_delta", in: library)
        finish = try context.pipeline("pbf_finish", in: library)
        push = try context.pipeline("pbf_push", in: library)
        profileClear = try context.pipeline("pbf_profile_clear", in: library)
        measure = try context.pipeline("pbf_measure", in: library)
        profile = context.device.makeBuffer(length: Self.profileBins * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
    }

    /// The shorter of two steps: one in which the fastest particle crosses
    /// less than one smoothing radius, and one short enough to hold up deep
    /// water. A pass carries pressure only a few particles far, so water
    /// under a column of depth D is squeezed in proportion to
    /// g D dt² / (n h²) before it pushes back. The step keeps that number at
    /// `squeeze` for a column as tall as the tank: measured, the foot of the
    /// dam-break column is then about 5% denser than water at rest and the
    /// mean density error over the run is under 1%. The step does not follow
    /// the state, because water squeezed at one step length and let go at a
    /// shorter one gives back more energy than it took.
    var stableStep: Double {
        guard let tank else { return .infinity }
        let h = Double(tank.smoothing)
        let passes = max(1, parameters["passes"].rounded())
        let firm = h * (Self.squeeze * passes / (parameters["gravity"] * Double(tank.height))).squareRoot()
        return min(firm, Self.courant * h / max(fastest, 1e-6))
    }

    /// A speed that counts as fast in this tank: that of water fallen its height.
    private var referenceSpeed: Double {
        (2 * parameters["gravity"] * Double(tank?.height ?? 1)).squareRoot()
    }

    var picture: WaterPicture {
        guard let tank else { return WaterPicture(view: .particleSlice, buffers: [], scalars: []) }
        return WaterPicture(view: .particleSlice, buffers: [position, velocity, density],
                            scalars: [tank.length, tank.height, tank.lattice.spacing, tank.smoothing, Float(referenceSpeed)], count: count)
    }

    // MARK: - Setup

    func configure(parameters newParameters: ParameterValues, shape: LatticeShape, scenario newScenario: WaterScenario) throws {
        parameters = newParameters
        scenario = newScenario
        let tank = ParticleTank(shape: shape)
        self.tank = tank
        calibrate(tank)

        let start = tank.fill(scenario)
        count = start.count
        blockCount = (count + Self.blockSize - 1) / Self.blockSize
        // New buffers every time: a renderer may still hold the old picture.
        let device = context.device
        let vectors = count * MemoryLayout<SIMD4<Float>>.stride
        position = device.makeBuffer(bytes: start, length: vectors, options: .storageModeShared)!
        velocity = device.makeBuffer(length: vectors, options: .storageModeShared)!
        memset(velocity.contents(), 0, vectors)
        sortedPosition = device.makeBuffer(length: vectors, options: .storageModeShared)!
        sortedVelocity = device.makeBuffer(length: vectors, options: .storageModeShared)!
        predicted = device.makeBuffer(length: vectors, options: .storageModeShared)!
        solved = device.makeBuffer(length: vectors, options: .storageModeShared)!
        multiplier = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModeShared)!
        cells = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
        density = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModeShared)!
        partials = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        index = CellIndex(device: device, kernels: cellKernels, origin: tank.lo, lengths: tank.hi - tank.lo, cellSize: tank.smoothing)
        time = 0
        fastest = 0

        // The first measurement needs the particles in cell order.
        let commands = context.queue.makeCommandBuffer()!
        encodeSortInPlace(commands: commands)
        commands.commit()
    }

    /// Puts the particles in cell order where they stand, without a step.
    func encodeSortInPlace(commands: MTLCommandBuffer) {
        guard count > 0, let encoder = commands.makeComputeCommandEncoder() else { return }
        begin(encoder, uniforms(dt: 0))
        encodeSort(encoder)
        encoder.endEncoding()
        guard let blit = commands.makeBlitCommandEncoder() else { return }
        let bytes = count * MemoryLayout<SIMD4<Float>>.stride
        blit.copy(from: sortedPosition, sourceOffset: 0, to: position, destinationOffset: 0, size: bytes)
        blit.copy(from: sortedVelocity, sourceOffset: 0, to: velocity, destinationOffset: 0, size: bytes)
        blit.endEncoding()
    }

    func setParameters(_ newParameters: ParameterValues) {
        parameters = newParameters
    }

    /// Scales the kernels so that a particle on the rest lattice has density
    /// one, and measures the constraint's gradient there. A few hundred
    /// lattice points, once per reset.
    private func calibrate(_ tank: ParticleTank) {
        let h = tank.smoothing
        let sums = tank.lattice.restSums(radius: h)
        poly = Float(1 / sums.poly)
        // The spiky kernel's gradient at zero distance, in the units that make the poly6 sum one.
        spiky = poly * (tank.dimension == 2 ? 7.5 : 64.0 / 7.0) / h
        restGradient = spiky * spiky * Float(sums.spikySquares)
    }

    private func uniforms(dt: Double) -> ParticleUniforms {
        guard let tank else { preconditionFailure("configure first") }
        let h = tank.smoothing
        let g = parameters["gravity"]
        let reach = Double(ParticleTank.reach(dimension: tank.dimension))
        let epsilon = 1e-6 * restGradient
        let shape = 1 - Self.tensileReach * Self.tensileReach
        let pump = parameters["pump"]
        return ParticleUniforms(
            // A slice keeps z at zero, inside bounds that never bind.
            lo: SIMD4(tank.lo.x, tank.lo.y, tank.dimension == 2 ? -1 : tank.lo.z, h),
            hi: SIMD4(tank.hi.x, tank.hi.y, tank.dimension == 2 ? 1 : tank.hi.z, Float(dt)),
            gravity: SIMD4(0, Float(-g), 0, dt > 0 ? Float(1 / dt) : 0),
            jet: SIMD4(0, 0, 0.02 * tank.length, 0.6 * tank.restLevel),
            count: UInt32(count),
            dimension: UInt32(tank.dimension),
            poly: poly,
            spiky: spiky,
            epsilon: epsilon,
            relax: Self.relaxation,
            tensile: Self.tensileStrength / (Self.relaxation * restGradient),
            tensileNorm: Float(1 / (shape * shape * shape)),
            // Water at rest beyond a wall: one particle per spacing^dimension, times the
            // poly6 shape integrated across the wall's plane, 32/35 (1 − x²)^3.5 or π/4 (1 − x²)⁴.
            wallScale: poly * Float(pow(reach, Double(tank.dimension))) * (tank.dimension == 2 ? 32.0 / 35.0 : .pi / 4),
            wallPower: tank.dimension == 2 ? 3.5 : 4,
            xsph: Float(min(0.5, parameters["viscosity"] * dt * 60)),
            margin: 0.05 * h,
            maxSpeed: Float(max(3 * referenceSpeed, 2 * pump)),
            jetSpeed: Float(pump)
        )
    }

    // MARK: - Encoding

    private func begin(_ encoder: MTLComputeCommandEncoder, _ uniforms: ParticleUniforms) {
        var uniforms = uniforms
        var grid = index.uniforms
        encoder.setBytes(&grid, length: MemoryLayout<CellGridUniforms>.stride, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<ParticleUniforms>.stride, index: 4)
    }

    /// One pass with a thread per particle.
    private func run(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ buffers: KeyValuePairs<Int, MTLBuffer>) {
        encoder.setComputePipelineState(pipeline)
        for (slot, buffer) in buffers { encoder.setBuffer(buffer, offset: 0, index: slot) }
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(Self.blockSize, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    /// Sorts the state into the cells of the predicted positions.
    private func encodeSort(_ encoder: MTLComputeCommandEncoder) {
        run(encoder, predict, [0: position, 1: velocity, 2: cells, 5: index.counts])
        index.encodeScan(encoder)
        run(encoder, sort, [0: position, 1: velocity, 2: cells, 5: index.counts, 6: index.starts,
                            7: sortedPosition, 8: sortedVelocity, 9: predicted, 10: multiplier])
    }

    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer) {
        guard count > 0, let encoder = commands.makeComputeCommandEncoder() else { return }
        begin(encoder, uniforms(dt: dt))
        let passes = max(1, Int(parameters["passes"].rounded()))
        for _ in 0..<steps {
            encodeSort(encoder)
            for pass in 1...passes {
                run(encoder, lambda, [0: predicted, 1: solved, 2: index.starts, 10: multiplier])
                if pass < passes {
                    run(encoder, delta, [0: solved, 1: predicted, 2: index.starts])
                } else {
                    run(encoder, finish, [0: solved, 2: index.starts, 7: sortedPosition, 8: sortedVelocity, 11: position, 12: velocity])
                }
            }
        }
        encoder.endEncoding()
        time += Double(steps) * dt
    }

    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer) {
        guard count > 0, let tank, let encoder = commands.makeComputeCommandEncoder() else { return }
        let radius = max(4 * disturbance.radius, 4 * tank.smoothing)
        var shove = ParticlePush(centre: SIMD4(disturbance.position.x, disturbance.position.y, 0, radius))
        let speed = simd_length(disturbance.velocity)
        if speed > 0 {
            // A drag: the water under the pointer is carried along, no faster than water falls in this tank.
            let pointer = disturbance.velocity * min(1, Float(referenceSpeed) / speed)
            shove.velocity = SIMD4(pointer.x, pointer.y, 0, 0.85)
        } else {
            // A tap: a burst, which from above the water lands on the surface below it.
            let bin = min(Self.profileBins - 1, max(0, Int((disturbance.position.x - tank.lo.x) / tank.length * Float(Self.profileBins))))
            shove.centre.y = min(shove.centre.y, tank.lo.y + surface[bin] - 0.4 * radius)
            shove.burst.x = disturbance.strength * 0.6 * Float(referenceSpeed)
        }
        begin(encoder, uniforms(dt: 0))
        encoder.setBytes(&shove, length: MemoryLayout<ParticlePush>.stride, index: 5)
        run(encoder, push, [0: position, 1: velocity])
        encoder.endEncoding()
    }

    func encodeMeasurement(commands: MTLCommandBuffer) {
        guard count > 0, let encoder = commands.makeComputeCommandEncoder() else { return }
        begin(encoder, uniforms(dt: 0))
        encoder.setComputePipelineState(profileClear)
        encoder.setBuffer(profile, offset: 0, index: 6)
        encoder.dispatchThreads(MTLSize(width: Self.profileBins, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: Self.profileBins, height: 1, depth: 1))

        encoder.setComputePipelineState(measure)
        for (slot, buffer) in [0: position!, 1: velocity!, 2: index.starts, 5: density!, 6: profile, 7: partials!] as KeyValuePairs {
            encoder.setBuffer(buffer, offset: 0, index: slot)
        }
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: Self.blockSize, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func readMeasurement() -> WaterMeasurement {
        guard count > 0, let tank else { return WaterMeasurement(values: [0, 0, 0, 0]) }
        let blocks = partials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
        var kinetic = 0.0, height = 0.0, excess = 0.0
        var speed2: Float = 0
        for b in 0..<blockCount {
            kinetic += Double(blocks[b].x)
            height += Double(blocks[b].y)
            excess += Double(blocks[b].z)
            speed2 = max(speed2, blocks[b].w)
        }
        let finite = kinetic.isFinite && height.isFinite && excess.isFinite
        let n = Double(count)
        let g = parameters["gravity"]
        if finite { fastest = Double(speed2.squareRoot()) }

        let bins = profile.contents().bindMemory(to: UInt32.self, capacity: Self.profileBins)
        for bin in 0..<Self.profileBins { surface[bin] = Float(bins[bin]) / Self.profileLevels * tank.height }

        let error = 100 * excess / n
        return WaterMeasurement(
            values: [kinetic / n, g * height / n, kinetic / n + g * height / n, error],
            readouts: [WaterReadout(latex: "N", value: n, format: "%.0f"),
                       WaterReadout(latex: #"|\mathbf{v}|_{\max}"#, value: fastest, format: "%.1f m/s"),
                       WaterReadout(latex: #"\overline{C^{+}}"#, value: error, format: "%.2f%%")],
            profile: WaterProfile(title: "SURFACE ALONG THE TANK", curves: [WaterProfile.Curve(latex: #"\eta(x)"#, values: surface), reference(tank)]),
            failure: finite ? nil : "The particles are no longer finite."
        )
    }

    /// What the surface is drawn against: Ritter's dam-break profile while
    /// it applies, and otherwise the level the water comes to rest at.
    private func reference(_ tank: ParticleTank) -> WaterProfile.Curve {
        let g = parameters["gravity"]
        let column = 2 * Double(tank.damWidth)
        let speed = (g * column).squareRoot()
        // Ritter's solution is for a reservoir without end and a floor without
        // end: it holds until the wave running back reaches the wall behind the column.
        guard scenario == .damBreak, time > 0, speed * time < Double(tank.damWidth) else {
            return WaterProfile.Curve(latex: #"\bar{h}"#, values: [Float](repeating: tank.restLevel, count: Self.profileBins), role: .other)
        }
        let gate = Double(tank.lo.x + tank.damWidth)
        let values = (0..<Self.profileBins).map { bin -> Float in
            let x = Double(tank.lo.x) + (Double(bin) + 0.5) / Double(Self.profileBins) * Double(tank.length)
            let xi = (x - gate) / time
            if xi <= -speed { return Float(column) }
            if xi >= 2 * speed { return 0 }
            return Float((2 * speed - xi) * (2 * speed - xi) / (9 * g))
        }
        return WaterProfile.Curve(latex: #"h_{\mathrm{Ritter}}"#, values: values, role: .other, isReference: true)
    }
}
