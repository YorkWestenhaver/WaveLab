import Foundation
import Metal

/// Matches `OceanParams` in Kernels/Water/Ocean.metal.
private struct OceanUniforms {
    var gravity: Float
    var depth: Float
    var chop: Float
    var phaseTime: Float = 0
    var windDirection: SIMD2<Float>
    var windSpeed: Float
    var spread: Float
    var gamma: Float
    var spreadNorm: Float
    var seed: UInt32 = 1
    var invBinWidth: Float
    var packet = SIMD4<Float>(repeating: 0)
    var carrier = SIMD2<Float>(repeating: 0)
    var pad = SIMD2<Float>(repeating: 0)
}

/// The state and GPU passes of `LinearOceanMethod`.
///
/// Cost per frame, whatever the time step: one pass to advance, one to build
/// the displacement spectrum, two inverse transforms of rank passes each, one
/// to pack the picture and one over the rows for the spectrum. O(N log N).
final class LinearOceanSolver: WaterSolver {
    private static let bins = 48
    private static let columns = bins + 1
    private static let rowsPerChunk = 256

    private let context: GPUContext
    private let fft: FFTKernels
    private let seedWind: MTLComputePipelineState
    private let addPacket: MTLComputePipelineState
    private let advance: MTLComputePipelineState
    private let displacementSpectrum: MTLComputePipelineState
    private let pack: MTLComputePipelineState
    private let spectrumRows: MTLComputePipelineState

    private var plan: FFTPlan?
    private var parameters = ParameterValues(defaultsOf: LinearOceanMethod())
    private var amplitude: MTLBuffer!
    private var zeta: MTLBuffer!
    private var displacement: MTLBuffer!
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

    init(context: GPUContext) throws {
        self.context = context
        let library = try context.library(client: try context.source(named: "Water/Ocean"))
        fft = try context.fftKernels(in: library)
        seedWind = try context.pipeline("ocean_seed_wind", in: library)
        addPacket = try context.pipeline("ocean_add_packet", in: library)
        advance = try context.pipeline("ocean_advance", in: library)
        displacementSpectrum = try context.pipeline("ocean_displacement_spectrum", in: library)
        pack = try context.pipeline("ocean_pack", in: library)
        spectrumRows = try context.pipeline("ocean_spectrum_rows", in: library)
    }

    var stableStep: Double { .infinity }

    var picture: WaterPicture {
        let lengths = plan?.shape.lengths ?? [1, 1]
        return WaterPicture(view: .surface, buffers: [surface], scalars: [lengths[0], lengths[1], referenceHeight, Float(parameters["depth"])])
    }

    // MARK: - Setup

    func configure(parameters newParameters: ParameterValues, shape: LatticeShape, scenario: WaterScenario) throws {
        parameters = newParameters
        if plan?.shape != shape { allocate(shape) }
        let patch = Double(shape.lengths[0])
        let nyquist = Double.pi / Double(shape.dx(axis: 0))
        let commands = context.queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!

        switch scenario {
        case .randomSea, .swell:
            spectrumMaxK = min(nyquist, 8 * LinearOceanMethod.peakWavenumber(wind: parameters["wind"]))
            encodeSites(encoder, seedWind, uniforms())
        case .drop, .waveGroup, .damBreak, .beach, .cylinder:
            memset(amplitude.contents(), 0, amplitude.length)
            var u = uniforms()
            if scenario == .waveGroup {
                let k = LinearOceanMethod.groupWavenumber(patch: patch)
                u.carrier = Float(k) * u.windDirection
                u.packet = SIMD4(-0.28 * Float(patch) * u.windDirection.x, -0.28 * Float(patch) * u.windDirection.y, Float(patch / 9), Float(0.14 / k))
                spectrumMaxK = min(nyquist, 2 * k)
            } else {
                u.packet = SIMD4(0, 0, Float(0.03 * patch), Float(0.008 * patch))
                spectrumMaxK = min(nyquist, 5 / (0.03 * patch))
            }
            encodeSites(encoder, addPacket, u)
        }
        encoder.endEncoding()
        commands.commit()
        needsReference = true
    }

    private func allocate(_ shape: LatticeShape) {
        precondition(shape.rank == 2, "The FFT ocean runs on a rank-2 lattice")
        let device = context.device
        let n = shape.totalCount
        plan = FFTPlan(context: context, shape: shape, kernels: fft)
        let complexBytes = n * MemoryLayout<SIMD2<Float>>.stride
        amplitude = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        zeta = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        displacement = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        surface = device.makeBuffer(length: n * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        blockCount = (n + 255) / 256
        partials = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        let rowCount = shape.extents[1]
        chunkCount = (rowCount + Self.rowsPerChunk - 1) / Self.rowsPerChunk
        rows = device.makeBuffer(length: rowCount * Self.columns * MemoryLayout<Float>.stride, options: .storageModeShared)!
        chunks = device.makeBuffer(length: chunkCount * Self.columns * MemoryLayout<Float>.stride, options: .storageModeShared)!
    }

    func setParameters(_ newParameters: ParameterValues) {
        parameters = newParameters
    }

    private func uniforms(phaseTime: Double = 0) -> OceanUniforms {
        let angle = parameters["direction"] * Double.pi / 180
        return OceanUniforms(
            gravity: Float(LinearOceanMethod.gravity),
            depth: Float(parameters["depth"]),
            chop: Float(parameters["chop"]),
            phaseTime: Float(phaseTime),
            windDirection: SIMD2(Float(cos(angle)), Float(sin(angle))),
            windSpeed: Float(parameters["wind"]),
            spread: Float(parameters["spread"]),
            gamma: Float(parameters["gamma"]),
            spreadNorm: Float(LinearOceanMethod.spreadingNorm(parameters["spread"])),
            invBinWidth: Float(Double(Self.bins) / spectrumMaxK)
        )
    }

    // MARK: - Encoding

    private func encodeSites(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ uniforms: OceanUniforms, second: MTLBuffer? = nil) {
        guard let plan else { return }
        var uniforms = uniforms
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        if let second { encoder.setBuffer(second, offset: 0, index: 1) }
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<OceanUniforms>.stride, index: 4)
        encoder.dispatchThreads(MTLSize(width: plan.shape.totalCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer) {
        guard let plan, let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        let patch = plan.shape.lengths[0]
        u.packet = SIMD4(disturbance.position.x, disturbance.position.y, max(disturbance.radius, 2 * plan.shape.dx(axis: 0)),
                         disturbance.strength * 0.004 * patch)
        encodeSites(encoder, addPacket, u)
        encoder.endEncoding()
    }

    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        // The rotation is exact, so the whole frame is one pass.
        encodeSites(encoder, advance, uniforms(phaseTime: Double(steps) * dt))
        encoder.endEncoding()
    }

    func encodeMeasurement(commands: MTLCommandBuffer) {
        guard let plan, let encoder = commands.makeComputeCommandEncoder() else { return }
        var u = uniforms()
        let uniformBytes = MemoryLayout<OceanUniforms>.stride

        encodeSites(encoder, displacementSpectrum, u, second: displacement)
        plan.encodeTransform(encoder, src: amplitude, dst: zeta, forward: false, normalized: false)
        plan.encodeTransform(encoder, src: displacement, dst: displacement, forward: false, normalized: false)

        encoder.setComputePipelineState(pack)
        encoder.setBuffer(zeta, offset: 0, index: 0)
        encoder.setBuffer(displacement, offset: 0, index: 1)
        encoder.setBuffer(surface, offset: 0, index: 2)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&u, length: uniformBytes, index: 4)
        encoder.setBuffer(partials, offset: 0, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let rowCount = plan.shape.extents[1]
        encoder.setComputePipelineState(spectrumRows)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        encoder.setBuffer(rows, offset: 0, index: 1)
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&u, length: uniformBytes, index: 4)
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
        var crest: Float = 0
        var finite = true
        for b in 0..<blockCount {
            squares += Double(blocks[b].x)
            if blocks[b].y.isFinite { crest = max(crest, blocks[b].y) } else { finite = false }
        }
        let sums = chunks.contents().bindMemory(to: Float.self, capacity: chunkCount * Self.columns)
        var columns = [Double](repeating: 0, count: Self.columns)
        for c in 0..<chunkCount {
            for j in 0..<Self.columns { columns[j] += Double(sums[c * Self.columns + j]) }
        }

        let g = LinearOceanMethod.gravity
        let meanSquare = squares / Double(plan.shape.totalCount)
        let total = 0.5 * g * columns[0]
        let potential = 0.5 * g * meanSquare
        let significant = 4 * meanSquare.squareRoot()
        if needsReference, finite {
            referenceHeight = Float(max(significant, Double(crest), 1e-3))
            needsReference = false
        }
        return WaterMeasurement(
            values: [total - potential, potential, total],
            readouts: [WaterReadout(latex: "H_s", value: significant, format: "%.2f m"),
                       WaterReadout(latex: #"\eta_{\max}"#, value: Double(crest), format: "%.2f m")],
            spectrum: columns[1...].map { Float(max($0, 0).squareRoot()) },
            spectrumMaxK: spectrumMaxK,
            failure: finite ? nil : "The surface is no longer finite."
        )
    }
}
