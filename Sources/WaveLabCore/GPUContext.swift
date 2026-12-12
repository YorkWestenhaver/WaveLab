import Foundation
import Metal

public enum WaveLabError: Error, LocalizedError {
    case noMetalDevice
    case missingResource(String)
    case missingKernel(String)

    public var errorDescription: String? {
        switch self {
        case .noMetalDevice: return "No Metal device is available."
        case .missingResource(let name): return "Resource \(name) is missing from the bundle."
        case .missingKernel(let name): return "Kernel \(name) is missing from the compiled library."
        }
    }
}

/// The compute pipelines for one model.
struct KernelSet {
    let fftAxis: MTLComputePipelineState
    let fftFused: MTLComputePipelineState
    let nonlinearPass: MTLComputePipelineState
    let diagX: MTLComputePipelineState
    let diagK: MTLComputePipelineState
    let reduceRows: MTLComputePipelineState
    let seedNoise: MTLComputePipelineState
    let sumSquares: MTLComputePipelineState
    let seedCompose: MTLComputePipelineState
    let poke: MTLComputePipelineState
}

/// Device, command queue, FFT twiddle table and the per-model kernel cache.
/// One context is shared by every simulation and by the renderer: command
/// buffers committed to its queue run in commit order, which is what keeps a
/// frame drawn between two simulation frames consistent.
public final class GPUContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue

    /// Twiddles exp(−2πi j / T), T = 2^twiddleLog2, for j below T / 2. Each is
    /// stored as the shear pair (tan(r / 2), sin r) of what is left of its
    /// angle after the nearest whole number of quarter turns.
    let twiddles: MTLBuffer
    static let twiddleLog2 = 11   // WL_TWIDDLE_LOG2 in Kernels.metal

    private let template: String
    private let lock = NSLock()
    private var cache: [String: KernelSet] = [:]

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw WaveLabError.noMetalDevice }
        self.device = device
        self.queue = queue

        guard let url = Bundle.module.url(forResource: "Kernels", withExtension: "metal") else {
            throw WaveLabError.missingResource("Kernels.metal")
        }
        self.template = try String(contentsOf: url, encoding: .utf8)

        precondition(1 << Self.twiddleLog2 == LatticeShape.maxAxisExtent)
        let period = 1 << Self.twiddleLog2
        var table = [SIMD2<Float>](repeating: .zero, count: period / 2)
        for j in 0..<(period / 2) {
            let turns = (j + period / 8) / (period / 4)
            let remainder = -2.0 * Double.pi * Double(j) / Double(period) + Double(turns) * Double.pi / 2
            table[j] = SIMD2(Float(tan(0.5 * remainder)), Float(sin(remainder)))
        }
        self.twiddles = device.makeBuffer(bytes: table, length: table.count * MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared)!
    }

    /// Compiles the kernel template with the model's Metal source, once.
    func kernels(for model: any WaveModel) throws -> KernelSet {
        let source = model.metalSource
        lock.lock()
        defer { lock.unlock() }
        if let cached = cache[source] { return cached }

        let full = template.replacingOccurrences(of: "// WAVELAB_MODEL_SOURCE", with: source)
        let library = try device.makeLibrary(source: full, options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw WaveLabError.missingKernel(name) }
            return try device.makeComputePipelineState(function: function)
        }
        let set = KernelSet(
            fftAxis: try pipeline("wl_fft_axis"),
            fftFused: try pipeline("wl_fft_fused"),
            nonlinearPass: try pipeline("wl_nonlinear_pass"),
            diagX: try pipeline("wl_diag_xspace"),
            diagK: try pipeline("wl_diag_kspace"),
            reduceRows: try pipeline("wl_reduce_rows"),
            seedNoise: try pipeline("wl_seed_noise"),
            sumSquares: try pipeline("wl_sum_squares"),
            seedCompose: try pipeline("wl_seed_compose"),
            poke: try pipeline("wl_poke")
        )
        cache[source] = set
        return set
    }
}
