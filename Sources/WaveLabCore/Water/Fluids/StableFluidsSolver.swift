import Foundation
import Metal
import simd

/// Matches `FluidParams` in Kernels/Water/StableFluids.metal.
private struct FluidUniforms {
    var cellsPerSpeed: Float = 0
    var inkCellsPerSpeed: Float = 0
    var diffusion: Float = 0
    var viscousTime: Float = 0
    var relaxation: Float = 1
    var speed: Float
    var cell: Float
    var invBinWidth: Float
    var peak: Float
    var scenario: UInt32
    var walled: UInt32
    var colour: UInt32 = 0
    var seed: UInt32 = 1
    var reflect: UInt32 = 0
    var pad = SIMD2<UInt32>(repeating: 0)
    var obstacle: SIMD4<Float>
    var stir = SIMD4<Float>(repeating: 0)
    var push = SIMD2<Float>(repeating: 0)
    var ink = SIMD2<Float>(repeating: 0)
}

/// Finds how often a signal swings through zero, from one sample a frame.
private struct SwingCounter {
    /// How many of the latest periods the frequency is averaged over.
    private static let periods = 4
    private var last = 0.0
    private var armed = false
    private var crossings: [Double] = []

    /// Takes the signal's value at `time`. `threshold` is how far below zero
    /// it must have been for the next upward crossing to count.
    mutating func add(_ value: Double, time: Double, threshold: Double) {
        if value < -threshold { armed = true }
        if armed, last <= 0, value > 0 {
            crossings.append(time)
            if crossings.count > Self.periods + 1 { crossings.removeFirst() }
            armed = false
        }
        last = value
    }

    /// Swings per unit of time, once two upward crossings have been seen.
    var frequency: Double? {
        guard crossings.count >= 2, crossings.last! > crossings.first! else { return nil }
        return Double(crossings.count - 1) / (crossings.last! - crossings.first!)
    }
}

/// The state and GPU passes of `StableFluidsMethod`.
///
/// A step is two half steps with a reflection between them (see the kernel
/// file). Its cost on N cells, in passes over the lattice: four to advect,
/// then two projections. In a periodic box a projection is two transforms of
/// two passes each around one k-space pass, and the reflection one more,
/// O(N log N) in all. With walls a projection is one pass for the flux,
/// one or two multigrid cycles of about five passes each and one to
/// subtract the gradient, and diffusion is one pass per sweep (one to three
/// at the Reynolds numbers offered), O(N) in all. A frame adds one pass for
/// the picture and, in a periodic box, one over the rows for the spectrum.
///
/// Measured on an Apple M5 Max with three other simulations sharing the
/// GPU, in milliseconds of GPU time a step: 0.19 on 512² and 0.75 on 1024²
/// in a periodic box; 0.22 on 512 × 256, 0.48 on 1024 × 512 and 1.13 on
/// 1024² with walls.
final class StableFluidsSolver: WaterSolver {
    private static let bins = 48
    private static let rowsPerChunk = 256
    /// Cells the fastest water may cross in one step. The scheme is stable
    /// beyond this; the cap keeps what a step interpolates local.
    static let cellsPerStep = 2.5
    /// The three pressure solves, each with its own remembered pressure to
    /// start from, and the multigrid cycles each gets.
    private enum Solve: Int, CaseIterable {
        /// For the mid-step flow. Its error is not in the state, so one cycle.
        case middle
        /// At the end of a step: what the state's divergence is left at.
        /// Two cycles from the last step's pressure leave the largest flux
        /// out of a cell between 2e-5 and 1e-4 of the stream once the flow
        /// is under way, and up to 3e-3 in the first moments of an
        /// impulsive start (StableFluidsTests asserts 1e-3 after 0.5 s).
        case end
        /// For a state the last pressures say nothing about: a fresh start or a stir.
        case cold

        var cycles: Int {
            switch self {
            case .middle: return 1
            case .end: return 2
            case .cold: return 10
            }
        }
    }
    /// The diffusion sweeps stop when what is left of their error is this share of it.
    private static let diffusionTolerance = 0.01

    private let context: GPUContext
    private let fft: FFTKernels
    private let seedSpectrum: MTLComputePipelineState
    private let seed: MTLComputePipelineState
    private let predict: MTLComputePipelineState
    private let correct: MTLComputePipelineState
    private let stir: MTLComputePipelineState
    private let projectSpectral: MTLComputePipelineState
    private let diffuse: MTLComputePipelineState
    private let flux: MTLComputePipelineState
    private let subtractGradient: MTLComputePipelineState
    private let reflect: MTLComputePipelineState
    private let pack: MTLComputePipelineState
    private let spectrumRows: MTLComputePipelineState

    private var plan: FFTPlan?
    private var parameters = ParameterValues(defaultsOf: StableFluidsMethod())
    private var scenario = WaterScenario.cylinder
    /// True when some cell is not fluid, so the pressure is solved on the grid.
    private var walled = true
    private var pressure: PressureSolver?

    // The state: velocity on the faces and ink at the centres, one float2 a cell.
    private var velocity: MTLBuffer!
    private var dye: MTLBuffer!
    // What a step writes on its way: the first trace of an advection, the
    // advected and then reflected flow, the mid-step flow, and the ink.
    private var velocityPredicted: MTLBuffer!
    private var velocityAdvected: MTLBuffer!
    private var velocityMiddle: MTLBuffer!
    private var dyePredicted: MTLBuffer!
    private var dyeNext: MTLBuffer!
    private var kinds: MTLBuffer!
    // Periodic box only: the transform of the advected velocity, and of the state.
    private var spectral: MTLBuffer?
    private var projected: MTLBuffer?
    private var rows: MTLBuffer?
    private var chunks: MTLBuffer?
    // The picture and the reduced sums.
    private var ink: MTLBuffer!
    private var flow: MTLBuffer!
    private var partials: MTLBuffer!
    private var blockCount = 1
    private var chunkCount = 1

    private var clock = 0.0
    private var largestSpeed = 1.0
    private var vorticityScale: Float = 1
    private var shedding = SwingCounter()
    /// Presses so far: each starts a stroke of the other ink, in a new direction.
    private var strokes = 0

    init(context: GPUContext) throws {
        self.context = context
        let library = try context.library(client: try context.source(named: "Water/StableFluids"))
        fft = try context.fftKernels(in: library)
        seedSpectrum = try context.pipeline("fluid_seed_spectrum", in: library)
        seed = try context.pipeline("fluid_seed", in: library)
        predict = try context.pipeline("fluid_advect_predict", in: library)
        correct = try context.pipeline("fluid_advect_correct", in: library)
        stir = try context.pipeline("fluid_stir", in: library)
        projectSpectral = try context.pipeline("fluid_project_spectral", in: library)
        diffuse = try context.pipeline("fluid_diffuse", in: library)
        flux = try context.pipeline("fluid_flux", in: library)
        subtractGradient = try context.pipeline("fluid_subtract_gradient", in: library)
        reflect = try context.pipeline("fluid_reflect", in: library)
        pack = try context.pipeline("fluid_pack", in: library)
        spectrumRows = try context.pipeline("fluid_spectrum_rows", in: library)
    }

    private var cell: Double { Double(plan?.shape.dx(axis: 0) ?? 1) }
    private var speed: Double { parameters["speed"] }
    private var viscosity: Double { StableFluidsMethod.viscosity(parameters, scenario: scenario) }
    private var spectrumMaxK: Double { min(Double.pi / cell, 4 * StableFluidsMethod.turbulencePeak) }

    /// Centre and radius of the cylinder, in metres from the centre of the box.
    private var obstacle: SIMD4<Float> {
        guard walled, let lengths = plan?.shape.lengths else { return .zero }
        let diameter = Float(StableFluidsMethod.cylinderDiameter)
        return SIMD4(-0.5 * lengths[0] + 3 * diameter, 0, 0.5 * diameter, 0)
    }

    var stableStep: Double { Self.cellsPerStep * cell / max(largestSpeed, 0.25 * speed) }

    var picture: WaterPicture {
        let lengths = plan?.shape.lengths ?? [1, 1]
        let obstacle = obstacle
        return WaterPicture(view: .flow, buffers: [ink, flow],
                            scalars: [lengths[0], lengths[1], Float(speed), vorticityScale, walled ? 0 : 1, obstacle.x, obstacle.y, obstacle.z])
    }

    // MARK: - Setup

    func configure(parameters newParameters: ParameterValues, shape: LatticeShape, scenario newScenario: WaterScenario) throws {
        parameters = newParameters
        scenario = newScenario
        walled = scenario == .cylinder
        if plan?.shape != shape { allocate(shape) }
        guard let plan else { return }
        if walled {
            if pressure == nil { pressure = try PressureSolver(context: context, shape: shape, kinds: kinds, memories: Solve.allCases.count) }
            pressure?.reset()
        } else if spectral == nil {
            let device = context.device
            let complexBytes = shape.totalCount * MemoryLayout<SIMD2<Float>>.stride
            spectral = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
            projected = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
            let rowCount = shape.extents[1]
            chunkCount = (rowCount + Self.rowsPerChunk - 1) / Self.rowsPerChunk
            rows = device.makeBuffer(length: rowCount * Self.bins * MemoryLayout<Float>.stride, options: .storageModeShared)!
            chunks = device.makeBuffer(length: chunkCount * Self.bins * MemoryLayout<Float>.stride, options: .storageModeShared)!
        }
        clock = 0
        largestSpeed = 1.5 * speed
        shedding = SwingCounter()
        strokes = 0

        let commands = context.queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!
        var u = uniforms()
        if scenario == .turbulence, let spectral {
            encodeSites(encoder, seedSpectrum, &u, [spectral])
            plan.encodeTransform(encoder, src: spectral, dst: spectral, forward: false, normalized: false)
        }
        encodeSites(encoder, seed, &u, [velocity, dye, spectral ?? velocity])
        if walled { pressure?.encodeKindsChanged(encoder) }
        encodeProjection(encoder, &u, from: velocity, into: velocity, solve: .cold)
        encoder.endEncoding()
        commands.commit()
    }

    private func allocate(_ shape: LatticeShape) {
        precondition(shape.rank == 2 && shape.dx(axis: 0) == shape.dx(axis: 1), "Stable fluids runs on a rank-2 lattice of square cells")
        let device = context.device
        let n = shape.totalCount
        plan = FFTPlan(context: context, shape: shape, kernels: fft)
        func field<T>(_ type: T.Type) -> MTLBuffer { device.makeBuffer(length: n * MemoryLayout<T>.stride, options: .storageModeShared)! }
        velocity = field(SIMD2<Float>.self)
        velocityPredicted = field(SIMD2<Float>.self)
        velocityAdvected = field(SIMD2<Float>.self)
        velocityMiddle = field(SIMD2<Float>.self)
        dye = field(SIMD2<Float>.self)
        dyePredicted = field(SIMD2<Float>.self)
        dyeNext = field(SIMD2<Float>.self)
        kinds = field(UInt8.self)
        ink = field(SIMD4<Float>.self)
        flow = field(SIMD2<Float>.self)
        blockCount = (n + 255) / 256
        partials = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        pressure = nil
        spectral = nil
        projected = nil
        rows = nil
        chunks = nil
    }

    func setParameters(_ newParameters: ParameterValues) {
        parameters = newParameters
    }

    private func uniforms() -> FluidUniforms {
        let code: UInt32
        switch scenario {
        case .turbulence: code = 1
        case .vortexPair: code = 2
        case .jet: code = 3
        case .taylorGreen: code = 4
        default: code = 0
        }
        return FluidUniforms(
            speed: Float(speed),
            cell: Float(cell),
            invBinWidth: Float(Double(Self.bins) / spectrumMaxK),
            peak: Float(StableFluidsMethod.turbulencePeak),
            scenario: code,
            walled: walled ? 1 : 0,
            obstacle: obstacle
        )
    }

    // MARK: - Encoding

    /// Binds what every fluid kernel reads at fixed indices: the lattice at
    /// 3, the uniforms at 4 and the kinds at 6. `buffers` take the remaining
    /// indices in order: 0, 1, 2, 5, 7, 8, 9.
    private func bind(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ uniforms: inout FluidUniforms, _ buffers: [MTLBuffer]) {
        guard let plan else { return }
        encoder.setComputePipelineState(pipeline)
        for (buffer, index) in zip(buffers, [0, 1, 2, 5, 7, 8, 9]) { encoder.setBuffer(buffer, offset: 0, index: index) }
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<FluidUniforms>.stride, index: 4)
        encoder.setBuffer(kinds, offset: 0, index: 6)
    }

    /// One thread per cell.
    private func encodeSites(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ uniforms: inout FluidUniforms, _ buffers: [MTLBuffer]) {
        guard let plan else { return }
        bind(encoder, pipeline, &uniforms, buffers)
        encoder.dispatchThreads(MTLSize(width: plan.shape.totalCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    /// Carries `field` along `carrier` for `time` into `result`, and the ink
    /// for `inkTime`, which may be zero to leave it where it is.
    private func encodeAdvection(_ encoder: MTLComputeCommandEncoder, _ uniforms: inout FluidUniforms, of field: MTLBuffer, by carrier: MTLBuffer,
                                 into result: MTLBuffer, time: Double, inkTime: Double) {
        uniforms.cellsPerSpeed = Float(time / cell)
        uniforms.inkCellsPerSpeed = Float(inkTime / cell)
        encodeSites(encoder, predict, &uniforms, [field, dye, velocityPredicted, dyePredicted, carrier])
        encodeSites(encoder, correct, &uniforms, [field, dye, velocityPredicted, dyePredicted, carrier, result, dyeNext])
        if inkTime != 0 { swap(&dye, &dyeNext) }
    }

    /// Writes `source` less the flux out of every cell into `result`, which
    /// may be `source` itself, and its reflection `2 result − source` into
    /// `reflection` when one is given. In a periodic box the result is also
    /// diffused for `viscousTime`.
    private func encodeProjection(_ encoder: MTLComputeCommandEncoder, _ uniforms: inout FluidUniforms, from source: MTLBuffer, into result: MTLBuffer,
                                  reflection: MTLBuffer? = nil, viscousTime: Double = 0, solve: Solve) {
        guard let plan else { return }
        if let pressure, walled {
            encodeSites(encoder, flux, &uniforms, [source, pressure.rightHandSide])
            pressure.encodeSolve(encoder, cycles: solve.cycles, memory: solve.rawValue)
            uniforms.reflect = reflection == nil ? 0 : 1
            encodeSites(encoder, subtractGradient, &uniforms, [source, pressure.pressures[solve.rawValue], result, reflection ?? result])
        } else if let spectral, let projected {
            uniforms.viscousTime = Float(viscosity * viscousTime)
            plan.encodeTransform(encoder, src: source, dst: spectral, forward: true, normalized: false)
            encodeSites(encoder, projectSpectral, &uniforms, [spectral, projected])
            plan.encodeTransform(encoder, src: projected, dst: result, forward: false, normalized: true)
            if let reflection {
                precondition(reflection === source, "The reflection replaces the flow it reflects")
                encodeSites(encoder, reflect, &uniforms, [result, reflection])
            }
        }
    }

    /// Implicit diffusion of `source` for `time` into `result`: red-black
    /// sweeps, over-relaxed by the factor that is optimal for the equation's
    /// diagonal dominance, until the tolerance is met.
    private func encodeDiffusion(_ encoder: MTLComputeCommandEncoder, _ uniforms: inout FluidUniforms, from source: MTLBuffer, into result: MTLBuffer, time: Double) {
        guard let plan else { return }
        let diffusion = viscosity * time / (cell * cell)
        let jacobi = 4 * diffusion / (1 + 4 * diffusion)
        let relaxation = 2 / (1 + (1 - jacobi * jacobi).squareRoot())
        let sweeps = relaxation - 1 > 1e-3 ? min(16, max(1, Int((log(Self.diffusionTolerance) / log(relaxation - 1)).rounded(.up)))) : 1
        uniforms.diffusion = Float(diffusion)
        uniforms.relaxation = Float(relaxation)
        for sweep in 0..<sweeps {
            for colour in 0..<2 {
                uniforms.colour = UInt32(colour)
                // The first sweep starts from the undiffused field itself.
                let neighbours = sweep == 0 && colour == 0 ? source : result
                let previous = sweep == 0 ? source : result
                bind(encoder, diffuse, &uniforms, [source, neighbours, previous, result])
                encoder.dispatchThreads(MTLSize(width: plan.shape.extents[0] / 2, height: plan.shape.extents[1], depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            }
        }
    }

    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        for _ in 0..<steps {
            encodeAdvection(encoder, &u, of: velocity, by: velocity, into: velocityAdvected, time: 0.5 * dt, inkTime: 0)
            encodeProjection(encoder, &u, from: velocityAdvected, into: velocityMiddle, reflection: velocityAdvected, solve: .middle)
            encodeAdvection(encoder, &u, of: velocityAdvected, by: velocityMiddle, into: velocity, time: 0.5 * dt, inkTime: dt)
            if walled {
                encodeDiffusion(encoder, &u, from: velocity, into: velocityAdvected, time: dt)
                encodeProjection(encoder, &u, from: velocityAdvected, into: velocity, solve: .end)
            } else {
                encodeProjection(encoder, &u, from: velocity, into: velocity, viscousTime: dt, solve: .end)
            }
        }
        encoder.endEncoding()
        clock += Double(steps) * dt
    }

    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        // A firm disturbance is a press: it starts a stroke and fires a puff.
        // A light one is the pointer dragging, and pushes the way it moves.
        let isPress = disturbance.strength > 0.75
        if isPress { strokes += 1 }
        var push: SIMD2<Float>
        if isPress {
            let heading = Float(strokes) * 2.399963
            push = 1.2 * Float(speed) * SIMD2(cos(heading), sin(heading))
        } else {
            push = 0.5 * disturbance.velocity
            let limit = 3 * Float(speed)
            if simd_length(push) > limit { push *= limit / simd_length(push) }
        }
        u.stir = SIMD4(disturbance.position.x, disturbance.position.y, max(1.5 * disturbance.radius, 3 * Float(cell)), 0)
        u.push = push * (disturbance.strength < 0 ? -1 : 1)
        u.ink = (isPress ? 1.0 : 0.7) * (strokes % 2 == 1 ? SIMD2<Float>(1, 0) : SIMD2<Float>(0, 1))
        encodeSites(encoder, stir, &u, [velocity, dye])
        encodeProjection(encoder, &u, from: velocity, into: velocity, solve: .cold)
        encoder.endEncoding()
    }

    func encodeMeasurement(commands: MTLCommandBuffer) {
        guard let plan, let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        bind(encoder, pack, &u, [velocity, dye, ink, partials, flow])
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if !walled, let projected, let rows, let chunks {
            let rowCount = plan.shape.extents[1]
            bind(encoder, spectrumRows, &u, [projected, rows])
            encoder.dispatchThreads(MTLSize(width: rowCount, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(64, spectrumRows.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            var dims = SIMD4<UInt32>(UInt32(rowCount), UInt32(Self.bins), UInt32(Self.rowsPerChunk), 0)
            encoder.setComputePipelineState(fft.reduceRows)
            encoder.setBuffer(rows, offset: 0, index: 0)
            encoder.setBuffer(chunks, offset: 0, index: 1)
            encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 2)
            encoder.dispatchThreads(MTLSize(width: Self.bins, height: chunkCount, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: Self.bins, height: 1, depth: 1))
        }
        encoder.endEncoding()
    }

    // MARK: - Reading back

    func readMeasurement() -> WaterMeasurement {
        guard let plan else { return WaterMeasurement(values: [0, 0, 0]) }
        let shape = plan.shape
        let cells = Double(shape.totalCount)
        let blocks = UnsafeBufferPointer(start: partials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount), count: blockCount)
        var squares = 0.0, circulation = 0.0
        var worst = SIMD2<Float>(repeating: 0)
        for block in blocks {
            squares += Double(block.x)
            circulation += Double(block.y)
            worst = simd_max(worst, SIMD2(block.z, block.w))
        }
        guard squares.isFinite, worst.x.isFinite, worst.y.isFinite else {
            return WaterMeasurement(values: [0, 0, 0], failure: "The flow is no longer finite.")
        }

        let length = StableFluidsMethod.referenceLength(scenario)
        let energy = 0.5 * squares / cells
        let enstrophy = 0.5 * circulation / (cells * cell * cell)
        largestSpeed = Double(worst.y.squareRoot())
        // Several times the root mean square: more where the vorticity sits
        // in thin layers and most of the box has none.
        vorticityScale = Float(max((walled ? 5 : 2.5) * (2 * enstrophy).squareRoot(), 0.5 * speed / length))

        var readouts: [WaterReadout] = []
        var spectrum: [Float] = []
        var profile: WaterProfile?
        if walled {
            let station = wakeStation(shape)
            let centreline = flowPointer[station.row * shape.extents[0] + station.probe]
            shedding.add(Double(centreline.y), time: clock, threshold: 0.02 * speed)
            if let frequency = shedding.frequency {
                readouts.append(WaterReadout(latex: #"\mathrm{St}"#, value: frequency * length / speed, format: "%.3f"))
            }
            profile = wakeProfile(shape, column: station.column)
        } else {
            readouts.append(WaterReadout(latex: #"\mathrm{Re}"#, value: (2 * energy).squareRoot() * length / viscosity, format: "%.0f"))
            if let chunks {
                let sums = chunks.contents().bindMemory(to: Float.self, capacity: chunkCount * Self.bins)
                spectrum = (0..<Self.bins).map { bin in
                    // Speed amplitude of the shell: the root of twice its share of the energy.
                    (0..<chunkCount).reduce(Float(0)) { $0 + sums[$1 * Self.bins + bin] }.squareRoot() / Float(cells)
                }
            }
        }
        readouts.append(WaterReadout(latex: #"|\mathbf{u}|_{\max}"#, value: largestSpeed, format: "%.2f m/s"))

        return WaterMeasurement(values: [energy, enstrophy * length * length, Double(worst.x) / speed],
                                readouts: readouts, spectrum: spectrum, spectrumMaxK: walled ? 0 : spectrumMaxK, profile: profile)
    }

    private var flowPointer: UnsafeMutablePointer<SIMD2<Float>> {
        flow.contents().bindMemory(to: SIMD2<Float>.self, capacity: plan?.shape.totalCount ?? 0)
    }

    /// Where the wake is measured: the row through the cylinder's centre,
    /// the column the swing counter watches and the column of the profile.
    private func wakeStation(_ shape: LatticeShape) -> (row: Int, probe: Int, column: Int) {
        let obstacle = obstacle
        func column(_ diameters: Float) -> Int {
            let x = obstacle.x + 2 * diameters * obstacle.z
            return min(shape.extents[0] - 3, max(0, Int((x / shape.lengths[0] + 0.5) * Float(shape.extents[0]))))
        }
        return (Int((obstacle.y / shape.lengths[1] + 0.5) * Float(shape.extents[1])), column(2), column(4))
    }

    /// The two velocity components along one column, at most 128 points,
    /// in units of the stream speed.
    private func wakeProfile(_ shape: LatticeShape, column: Int) -> WaterProfile {
        let stride = max(1, shape.extents[1] / 128)
        let field = flowPointer
        let scale = Float(1 / speed)
        var along: [Float] = [], across: [Float] = []
        for row in Swift.stride(from: stride / 2, to: shape.extents[1], by: stride) {
            let value = field[row * shape.extents[0] + column] * scale
            along.append(value.x)
            across.append(value.y)
        }
        return WaterProfile(title: "VELOCITY ACROSS THE WAKE, 4 DIAMETERS BEHIND",
                            curves: [.init(latex: "u/U", values: along, role: .total), .init(latex: "v/U", values: across, role: .kinetic)])
    }
}
