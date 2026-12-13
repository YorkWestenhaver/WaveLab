import Foundation
import Metal

/// Matches `HOSParams` in Kernels/Water/HOS.metal.
private struct HOSUniforms {
    var gravity = Float(LinearOceanMethod.gravity)
    var depth: Float
    var dt: Float = 0
    var damping: Float = 0
    var stage: UInt32 = 0
    var scale: Float = 1
    var invBinWidth: Float = 0
    var band: Float = 1
}

/// The state and GPU passes of `HOSWavesMethod`.
///
/// The state is the ocean's amplitude field A(k), which holds the height and
/// the surface potential in one complex number per wavevector. A step is
/// fourth-order Runge–Kutta with the linear part integrated exactly, so with
/// nothing to interact a step of any length is the ocean's rotation.
///
/// Cost. One evaluation of the right-hand side is 7 transforms of `rank`
/// passes each (3.5 round trips through k-space), and every pointwise
/// product rides on a transform's first pass. A step is four evaluations and
/// four passes that combine them: 28 transforms, 60 passes over memory in
/// rank 2. The measurement of a frame evaluates the right-hand side at the
/// new state (8 transforms, with the slope for the picture), and the next
/// frame's first step starts from that evaluation, so a frame of n steps
/// costs 28 n + 1 transforms. O(N log N) per step; nothing per site runs on
/// the CPU.
///
/// Dealiasing is the 2/(M+1) rule for M = 3: the state keeps wavenumbers
/// below half the grid's Nyquist limit, so a grid of n points across resolves
/// waves down to 4 cells and the cubic products alias only outside the kept
/// band. The band is narrowed further where the starting sea is tall: the
/// expansion in powers of the height fails for waves much shorter than the
/// height of the surface they ride on, so none is kept with k·a_s above
/// `heightLimit`, a_s being half the significant height at the start.
///
/// Filter: each amplitude is multiplied by exp(−ν (k/k_top)¹⁶ |dt|) per step,
/// with k_top the top of the kept band and ν the frequency of the wave there
/// times `filterRate`. It removes what a steepening crest sends to the top of
/// the band, as a whitecap would, and leaves the lower three quarters of the
/// band alone: at k_top/2 the rate is ν/65536. It is the only part of a step
/// that time reversal does not undo.
final class HOSWavesSolver: WaterSolver {
    /// The fields of the work buffer: `HOS_SURFACE`... in HOS.metal.
    private enum Field: Int, CaseIterable {
        case surface, velocity, laplacian, products, cubic, slope
    }

    /// What a transform's load hook does: `HOS_LOAD_SURFACE`... in HOS.metal.
    private enum Load: UInt32 {
        case surface = 1, velocity, laplacian, slope, products, linearOperator, cubic, flux
    }

    private typealias Slot = (buffer: MTLBuffer, offset: Int)

    private static let bins = OceanSeeding.bins
    private static let columns = bins + 2
    private static let rowsPerChunk = 256

    private let context: GPUContext
    private let fft: FFTKernels
    private let seeding: OceanSeeding
    private let bandLimit: MTLComputePipelineState
    private let stage: MTLComputePipelineState
    private let pack: MTLComputePipelineState
    private let spectrumRows: MTLComputePipelineState

    private var plan: FFTPlan?
    private var parameters = ParameterValues(defaultsOf: HOSWavesMethod())
    /// A(k) at the start of the step, the state of the stage being
    /// evaluated, and the sum that becomes the next A(k).
    private var amplitude: MTLBuffer!
    private var stageState: MTLBuffer!
    private var sum: MTLBuffer!
    /// One lattice of complex values per `Field`, side by side.
    private var work: MTLBuffer!
    private var surface: MTLBuffer!
    private var partials: MTLBuffer!
    private var rows: MTLBuffer!
    private var chunks: MTLBuffer!
    private var blockCount = 1
    private var chunkCount = 1
    private var spectrumMaxK = 1.0
    /// A height that counts as large for the current state; fixed by the
    /// first measurement after `configure`.
    private var referenceHeight: Float = 1
    private var needsReference = true
    /// True while the work buffer holds the right-hand side at `amplitude`.
    private var rateIsCurrent = false
    /// Fastest motion of the surface at the last measurement, in m/s.
    private var surfaceSpeed = 0.0
    /// The share of the quarter-lattice band the state keeps.
    private var band = 1.0
    /// The largest wavenumber the state keeps.
    private var topWavenumber: Double { band * (plan.map { HOSWavesMethod.topWavenumber($0.shape) } ?? 0) }

    init(context: GPUContext) throws {
        self.context = context
        let library = try OceanSeeding.library(context: context, kernelFile: "Water/HOS")
        fft = try context.fftKernels(in: library)
        seeding = try OceanSeeding(context: context, library: library)
        bandLimit = try context.pipeline("hos_band_limit", in: library)
        stage = try context.pipeline("hos_stage", in: library)
        pack = try context.pipeline("hos_pack", in: library)
        spectrumRows = try context.pipeline("hos_spectrum_rows", in: library)
    }

    /// The fastest kept wave turns by at most a radian in a step, and by
    /// less where the moving surface Doppler-shifts it. Runge–Kutta's own
    /// limit is 2.8 radians; the margin is for accuracy.
    var stableStep: Double {
        guard plan != nil else { return .infinity }
        return 1 / (LinearOceanMethod.frequency(k: topWavenumber, depth: parameters["depth"]) + 2 * topWavenumber * surfaceSpeed)
    }

    var picture: WaterPicture {
        let lengths = plan?.shape.lengths ?? [1, 1]
        return WaterPicture(view: .surface, buffers: [surface], scalars: [lengths[0], lengths[1], referenceHeight, Float(parameters["depth"])])
    }

    // MARK: - Setup

    func configure(parameters newParameters: ParameterValues, shape: LatticeShape, scenario: WaterScenario) throws {
        parameters = newParameters
        if plan?.shape != shape { allocate(shape) }
        guard let plan else { return }
        band = 1
        let commands = context.queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!
        var u = uniforms()
        if let train = HOSWavesMethod.waveTrain(scenario, parameters, patch: Double(shape.lengths[0])) {
            write(train, shape: shape)
            spectrumMaxK = min(Double.pi / Double(shape.dx(axis: 0)), (scenario == .stokesWave ? 4 : 2) * train.wavenumber)
        } else {
            spectrumMaxK = seeding.encodeStart(scenario, parameters: parameters, plan: plan, amplitude: amplitude, encoder: encoder)
            u.scale = Float(parameters["height"])
        }
        encodeSites(encoder, bandLimit, u)
        encoder.setComputePipelineState(fft.sumSquares)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        encoder.setBuffer(partials, offset: 0, index: 1)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()

        // The expansion in powers of the height does not hold for waves much
        // shorter than the sea is tall, so those are left out as well.
        let blocks = partials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
        let power = (0..<blockCount).reduce(0.0) { $0 + Double(blocks[$1].x) }
        let significantAmplitude = 2 * (0.5 * power).squareRoot()
        band = min(1, HOSWavesMethod.heightLimit / max(topWavenumber * significantAmplitude, 1e-12))
        if band < 1, let narrow = context.queue.makeCommandBuffer(), let encoder = narrow.makeComputeCommandEncoder() {
            encodeSites(encoder, bandLimit, uniforms())
            encoder.endEncoding()
            narrow.commit()
        }
        needsReference = true
        rateIsCurrent = false
        surfaceSpeed = 0
    }

    private func allocate(_ shape: LatticeShape) {
        precondition(shape.rank == 2, "The high-order spectral method runs on a rank-2 lattice")
        let device = context.device
        let n = shape.totalCount
        plan = FFTPlan(context: context, shape: shape, kernels: fft)
        let complexBytes = n * MemoryLayout<SIMD2<Float>>.stride
        amplitude = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        stageState = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        sum = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        work = device.makeBuffer(length: Field.allCases.count * complexBytes, options: .storageModeShared)!
        surface = device.makeBuffer(length: n * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        blockCount = (n + 255) / 256
        partials = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        let rowCount = shape.extents[1]
        chunkCount = (rowCount + Self.rowsPerChunk - 1) / Self.rowsPerChunk
        rows = device.makeBuffer(length: rowCount * Self.columns * MemoryLayout<Float>.stride, options: .storageModeShared)!
        chunks = device.makeBuffer(length: chunkCount * Self.columns * MemoryLayout<Float>.stride, options: .storageModeShared)!
    }

    /// Writes a wave train's few amplitudes: a third-order Stokes wave
    /// travelling along x, and a sideband on each side of it when the train
    /// has a ripple.
    private func write(_ train: HOSWavesMethod.WaveTrain, shape: LatticeShape) {
        let sites = amplitude.contents().bindMemory(to: SIMD2<Float>.self, capacity: shape.totalCount)
        memset(amplitude.contents(), 0, amplitude.length)
        /// Where the transform's bit-reversed layout keeps the wave with `mode` crests across the box.
        func site(_ mode: Int) -> Int {
            let index = mode & (shape.extents[0] - 1)
            return (0..<shape.log2Extents[0]).reduce(0) { $0 << 1 | (index >> $1) & 1 }
        }
        let g = LinearOceanMethod.gravity
        for (index, harmonic) in train.harmonics.enumerated() {
            let mode = (index + 1) * train.waves
            // A(±k) = (η_k ± (ω/g) φ_k) / 2 for η_k cos θ and φ_k sin θ.
            let psi = LinearOceanMethod.frequency(k: Double(index + 1) * train.wavenumber, depth: parameters["depth"]) / g * harmonic.potential
            sites[site(mode)] = SIMD2(Float(0.5 * (harmonic.height + psi)), 0)
            sites[site(-mode)] = SIMD2(Float(0.5 * (harmonic.height - psi)), 0)
        }
        // The phase of the growing mode at the fastest-growing wavelength.
        let ripple = train.ripple * train.amplitude * 0.5.squareRoot()
        for side in [-1, 1] where train.ripple != 0 {
            sites[site(train.waves + side * train.sideband)] = SIMD2(Float(ripple), Float(-ripple))
        }
    }

    func setParameters(_ newParameters: ParameterValues) {
        parameters = newParameters
        rateIsCurrent = false
    }

    private func uniforms(dt: Double = 0, stage: Int = 0) -> HOSUniforms {
        let top = LinearOceanMethod.frequency(k: topWavenumber, depth: parameters["depth"])
        return HOSUniforms(depth: Float(parameters["depth"]), dt: Float(dt), damping: Float(HOSWavesMethod.filterRate * top), stage: UInt32(stage),
                           invBinWidth: Float(Double(Self.bins) / spectrumMaxK), band: Float(band))
    }

    // MARK: - Encoding

    /// One thread per site of the state, with the lattice, the uniforms and
    /// the work buffer bound where the kernels of HOS.metal expect them.
    private func encodeSites(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ uniforms: HOSUniforms) {
        guard let plan else { return }
        var uniforms = uniforms
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        encoder.setBuffer(stageState, offset: 0, index: 1)
        encoder.setBuffer(sum, offset: 0, index: 2)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<HOSUniforms>.stride, index: 4)
        encoder.setBuffer(work, offset: 0, index: 5)
        encoder.dispatchThreads(MTLSize(width: plan.shape.totalCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    private func slot(_ field: Field) -> Slot {
        (work, field.rawValue * amplitude.length)
    }

    /// A transform of every axis, with `load` riding on its first pass.
    /// Forward transforms are normalised, so every spectrum is in amplitudes.
    private func encodeTransform(_ encoder: MTLComputeCommandEncoder, _ load: Load, from src: Slot, to dst: Slot, forward: Bool, aux: MTLBuffer? = nil) {
        guard let plan else { return }
        let coefficients = FFTPlan.padded([Float(LinearOceanMethod.gravity), Float(parameters["depth"])])
        let axes = forward ? Array(0..<plan.shape.rank) : Array((0..<plan.shape.rank).reversed())
        for (index, axis) in axes.enumerated() {
            let from = index == 0 ? src : dst
            plan.encodePass(encoder, axis: axis, src: from.buffer, srcOffset: from.offset, dst: dst.buffer, dstOffset: dst.offset, aux: aux,
                            flags: index == 0 ? load.rawValue : 0, direction: forward ? 1 : -1, scale: forward ? plan.inverseScale(axis) : 1,
                            load: index == 0 ? coefficients : nil)
        }
    }

    /// The right-hand side at `state`, left in the work buffer as the three
    /// spectra `hos_rate` reads. With `measuring` it also packs the picture.
    private func encodeRate(_ encoder: MTLComputeCommandEncoder, of state: MTLBuffer, measuring: Bool = false) {
        let from: Slot = (state, 0)
        encodeTransform(encoder, .surface, from: from, to: slot(.surface), forward: false)
        encodeTransform(encoder, .velocity, from: from, to: slot(.velocity), forward: false)
        encodeTransform(encoder, .laplacian, from: from, to: slot(.laplacian), forward: false)
        if measuring {
            encodeTransform(encoder, .slope, from: from, to: slot(.slope), forward: false)
            encodePack(encoder)
        }
        encodeTransform(encoder, .products, from: slot(.surface), to: slot(.products), forward: true)
        encodeTransform(encoder, .linearOperator, from: slot(.products), to: slot(.cubic), forward: false)
        encodeTransform(encoder, .cubic, from: slot(.cubic), to: slot(.cubic), forward: true, aux: work)
        encodeTransform(encoder, .flux, from: slot(.velocity), to: slot(.velocity), forward: true, aux: work)
    }

    private func encodePack(_ encoder: MTLComputeCommandEncoder) {
        guard let plan else { return }
        encoder.setComputePipelineState(pack)
        encoder.setBuffer(work, offset: 0, index: 0)
        encoder.setBuffer(surface, offset: 0, index: 2)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBuffer(partials, offset: 0, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer) {
        guard let plan, let encoder = commands.makeComputeCommandEncoder() else { return }
        // Wide enough to sit inside the kept band.
        seeding.encodeBump(disturbance, minimumRadius: Float(2 * Double.pi / topWavenumber), parameters: parameters, plan: plan, amplitude: amplitude, encoder: encoder)
        encodeSites(encoder, bandLimit, uniforms())
        encoder.endEncoding()
        rateIsCurrent = false
    }

    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        for step in 0..<steps {
            for stageIndex in 1...4 {
                // The measurement of the last frame already evaluated the first stage of this one.
                if stageIndex > 1 || step > 0 || !rateIsCurrent {
                    encodeRate(encoder, of: stageIndex == 1 ? amplitude : stageState)
                }
                encodeSites(encoder, stage, uniforms(dt: dt, stage: stageIndex))
            }
        }
        encoder.endEncoding()
        rateIsCurrent = false
    }

    func encodeMeasurement(commands: MTLCommandBuffer) {
        guard let plan, let encoder = commands.makeComputeCommandEncoder() else { return }
        encodeRate(encoder, of: amplitude, measuring: true)
        rateIsCurrent = true

        var u = uniforms()
        let rowCount = plan.shape.extents[1]
        encoder.setComputePipelineState(spectrumRows)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        encoder.setBuffer(rows, offset: 0, index: 1)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&u, length: MemoryLayout<HOSUniforms>.stride, index: 4)
        encoder.setBuffer(work, offset: 0, index: 5)
        encoder.dispatchThreads(MTLSize(width: rowCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(64, spectrumRows.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))

        var dims = SIMD4<UInt32>(UInt32(rowCount), UInt32(Self.columns), UInt32(Self.rowsPerChunk), 0)
        encoder.setComputePipelineState(fft.reduceRows)
        encoder.setBuffer(rows, offset: 0, index: 0)
        encoder.setBuffer(chunks, offset: 0, index: 1)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 2)
        encoder.dispatchThreads(MTLSize(width: Self.columns, height: chunkCount, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: Self.columns, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func readMeasurement() -> WaterMeasurement {
        guard let plan else { return WaterMeasurement(values: [0, 0, 0]) }
        let blocks = partials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
        var squares = 0.0
        var top = SIMD3<Float>(repeating: 0)   // crest, slope squared, speed squared
        for b in 0..<blockCount {
            squares += Double(blocks[b].x)
            top = pointwiseMax(top, SIMD3(blocks[b].y, blocks[b].z, blocks[b].w))
        }
        let sums = chunks.contents().bindMemory(to: Float.self, capacity: chunkCount * Self.columns)
        var columns = [Double](repeating: 0, count: Self.columns)
        for c in 0..<chunkCount {
            for j in 0..<Self.columns { columns[j] += Double(sums[c * Self.columns + j]) }
        }

        let meanSquare = squares / Double(plan.shape.totalCount)
        let kinetic = columns[1]
        let potential = 0.5 * LinearOceanMethod.gravity * meanSquare
        let significant = 4 * meanSquare.squareRoot()
        let steepness = Double(top.y).squareRoot()
        let finite = (squares + kinetic + Double(top.y) + Double(top.z)).isFinite
        if finite {
            surfaceSpeed = Double(top.z).squareRoot()
            if needsReference {
                referenceHeight = Float(max(significant, Double(top.x), 1e-3))
                needsReference = false
            }
        }
        // Centimetres count on a wave train a few metres long.
        let lengthFormat = referenceHeight < 0.5 ? "%.3f m" : "%.2f m"
        return WaterMeasurement(
            values: [kinetic, potential, kinetic + potential],
            readouts: [WaterReadout(latex: "H_s", value: significant, format: lengthFormat),
                       WaterReadout(latex: #"\eta_{\max}"#, value: Double(top.x), format: lengthFormat),
                       WaterReadout(latex: #"|\nabla\eta|_{\max}"#, value: steepness, format: "%.2f"),
                       WaterReadout(latex: #"\lambda_{\min}"#, value: 2 * Double.pi / topWavenumber, format: "%.2f m")],
            spectrum: columns[2...].map { Float(max($0, 0).squareRoot()) },
            spectrumMaxK: spectrumMaxK,
            failure: finite && steepness < HOSWavesMethod.breakingSlope ? nil : "The wave is breaking, which this method cannot follow."
        )
    }
}
