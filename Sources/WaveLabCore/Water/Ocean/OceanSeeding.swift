import Foundation
import Metal

/// Matches `OceanParams` in Kernels/Water/OceanSpectrum.metal.
struct OceanUniforms {
    var gravity: Float
    var depth: Float
    var chop: Float = 0
    var phaseTime: Float = 0
    var windDirection: SIMD2<Float>
    var windSpeed: Float
    var spread: Float
    var gamma: Float
    var spreadNorm: Float
    var seed: UInt32 = 1
    var invBinWidth: Float = 0
    var packet = SIMD4<Float>(repeating: 0)
    var carrier = SIMD2<Float>(repeating: 0)
    var pad = SIMD2<Float>(repeating: 0)

    /// The sea that a method's `wind`, `direction`, `spread`, `gamma` and
    /// `depth` parameters describe.
    init(_ p: ParameterValues) {
        let angle = p["direction"] * Double.pi / 180
        gravity = Float(LinearOceanMethod.gravity)
        depth = Float(p["depth"])
        windDirection = SIMD2(Float(cos(angle)), Float(sin(angle)))
        windSpeed = Float(p["wind"])
        spread = Float(p["spread"])
        gamma = Float(p["gamma"])
        spreadNorm = Float(LinearOceanMethod.spreadingNorm(p["spread"]))
    }
}

/// The starting states of the sea scenarios, and the bump a pointer drops, as
/// wave amplitudes A(k). Every method whose state is that spectrum builds its
/// start here, so two of them given one scenario, seed and set of parameters
/// start from the same sea.
struct OceanSeeding {
    /// Shells of |k| in the measured spectrum: `OCEAN_BINS`.
    static let bins = 48

    private let seedWind: MTLComputePipelineState
    private let addPacket: MTLComputePipelineState

    /// Compiles a method's kernel file as a client of the FFT core, with the
    /// shared spectrum code ahead of it.
    static func library(context: GPUContext, kernelFile: String) throws -> MTLLibrary {
        try context.library(client: try context.source(named: "Water/OceanSpectrum") + "\n" + context.source(named: kernelFile))
    }

    init(context: GPUContext, library: MTLLibrary) throws {
        seedWind = try context.pipeline("ocean_seed_wind", in: library)
        addPacket = try context.pipeline("ocean_add_packet", in: library)
    }

    /// One thread per site of `amplitude`, with the lattice and the uniforms
    /// bound where every kernel that takes `OceanParams` expects them.
    static func encode(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, amplitude: MTLBuffer, second: MTLBuffer? = nil,
                       plan: FFTPlan, uniforms: OceanUniforms) {
        var uniforms = uniforms
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(amplitude, offset: 0, index: 0)
        if let second { encoder.setBuffer(second, offset: 0, index: 1) }
        encoder.setBuffer(plan.lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<OceanUniforms>.stride, index: 4)
        encoder.dispatchThreads(MTLSize(width: plan.shape.totalCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    /// Writes the starting amplitudes of `.randomSea`, `.swell`, `.drop` or
    /// `.waveGroup` into `amplitude`. Returns the wavenumber the spectrum
    /// chart should reach for that state.
    func encodeStart(_ scenario: WaterScenario, parameters: ParameterValues, plan: FFTPlan, amplitude: MTLBuffer,
                     encoder: MTLComputeCommandEncoder) -> Double {
        let patch = Double(plan.shape.lengths[0])
        let nyquist = Double.pi / Double(plan.shape.dx(axis: 0))
        var u = OceanUniforms(parameters)
        let spectrumMaxK: Double
        switch scenario {
        case .randomSea, .swell:
            Self.encode(encoder, seedWind, amplitude: amplitude, plan: plan, uniforms: u)
            return min(nyquist, 8 * LinearOceanMethod.peakWavenumber(wind: parameters["wind"]))
        case .waveGroup:
            let k = LinearOceanMethod.groupWavenumber(patch: patch)
            u.carrier = Float(k) * u.windDirection
            u.packet = SIMD4(-0.28 * Float(patch) * u.windDirection.x, -0.28 * Float(patch) * u.windDirection.y, Float(patch / 9), Float(0.14 / k))
            spectrumMaxK = min(nyquist, 2 * k)
        default:
            u.packet = SIMD4(0, 0, Float(0.03 * patch), Float(0.008 * patch))
            spectrumMaxK = min(nyquist, 5 / (0.03 * patch))
        }
        memset(amplitude.contents(), 0, amplitude.length)
        Self.encode(encoder, addPacket, amplitude: amplitude, plan: plan, uniforms: u)
        return spectrumMaxK
    }

    /// Adds the bump of a disturbance to the running amplitudes. A bump
    /// narrower than `minimumRadius` is widened to it.
    func encodeBump(_ disturbance: WaterDisturbance, minimumRadius: Float, parameters: ParameterValues, plan: FFTPlan, amplitude: MTLBuffer,
                    encoder: MTLComputeCommandEncoder) {
        var u = OceanUniforms(parameters)
        u.packet = SIMD4(disturbance.position.x, disturbance.position.y, max(disturbance.radius, minimumRadius),
                         disturbance.strength * 0.004 * plan.shape.lengths[0])
        Self.encode(encoder, addPacket, amplitude: amplitude, plan: plan, uniforms: u)
    }
}
