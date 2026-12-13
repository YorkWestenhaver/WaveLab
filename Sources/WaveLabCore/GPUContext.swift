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

/// The compute pipelines of the FFT core, as compiled into one client's library.
struct FFTKernels {
    let axis: MTLComputePipelineState
    let fused: MTLComputePipelineState
    let reduceRows: MTLComputePipelineState
    let sumSquares: MTLComputePipelineState
}

/// The compute pipelines for one wave model.
struct KernelSet {
    let fft: FFTKernels
    let nonlinearPass: MTLComputePipelineState
    let diagX: MTLComputePipelineState
    let diagK: MTLComputePipelineState
    let seedNoise: MTLComputePipelineState
    let seedCompose: MTLComputePipelineState
    let poke: MTLComputePipelineState
}

/// Device, command queue, FFT twiddle table and the cache of compiled kernel
/// libraries. One context is shared by every simulation and by the renderer:
/// command buffers committed to its queue run in commit order, which is what
/// keeps a frame drawn between two simulation frames consistent.
public final class GPUContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue

    /// Twiddles exp(−2πi j / T), T = 2^twiddleLog2, for j below T / 2. Each is
    /// stored as the shear pair (tan(r / 2), sin r) of what is left of its
    /// angle after the nearest whole number of quarter turns.
    let twiddles: MTLBuffer
    static let twiddleLog2 = 11   // WL_TWIDDLE_LOG2 in FFTCore.metal

    private let lock = NSLock()
    private var sources: [String: String] = [:]
    private var libraries: [String: MTLLibrary] = [:]
    private var waveKernels: [String: KernelSet] = [:]

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw WaveLabError.noMetalDevice }
        self.device = device
        self.queue = queue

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

    /// The text of a kernel file in the bundle, e.g. "WaveKernels" or "Water/Ocean".
    func source(named name: String) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        if let cached = sources[name] { return cached }
        let path = "Kernels/\(name)" as NSString
        guard let url = Bundle.module.url(forResource: path.lastPathComponent, withExtension: "metal", subdirectory: path.deletingLastPathComponent) else {
            throw WaveLabError.missingResource("\(name).metal")
        }
        let text = try String(contentsOf: url, encoding: .utf8)
        sources[name] = text
        return text
    }

    /// Compiles the FFT core with a client's source appended, once per source.
    func library(client: String) throws -> MTLLibrary {
        let core = try source(named: "FFTCore")
        lock.lock()
        defer { lock.unlock() }
        if let cached = libraries[client] { return cached }
        let library = try device.makeLibrary(source: core + "\n" + client, options: nil)
        libraries[client] = library
        return library
    }

    /// Compiles the named kernel files together, in order, once per list:
    /// for a client of something other than the FFT core. `exact` turns off
    /// the compiler's fast-math rewrites, for kernels whose results must be
    /// the same to the last bit wherever they are computed.
    func library(files: [String], exact: Bool = false) throws -> MTLLibrary {
        let text = try files.map(source(named:)).joined(separator: "\n")
        let key = (exact ? "exact\n" : "") + text
        lock.lock()
        defer { lock.unlock() }
        if let cached = libraries[key] { return cached }
        let options = MTLCompileOptions()
        if exact { options.mathMode = .safe }
        let library = try device.makeLibrary(source: text, options: options)
        libraries[key] = library
        return library
    }

    func pipeline(_ name: String, in library: MTLLibrary) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else { throw WaveLabError.missingKernel(name) }
        return try device.makeComputePipelineState(function: function)
    }

    func fftKernels(in library: MTLLibrary) throws -> FFTKernels {
        FFTKernels(axis: try pipeline("wl_fft_axis", in: library), fused: try pipeline("wl_fft_fused", in: library),
                   reduceRows: try pipeline("wl_reduce_rows", in: library), sumSquares: try pipeline("wl_sum_squares", in: library))
    }

    /// Compiles the wave kernels with the model's Metal source, once.
    func kernels(for model: any WaveModel) throws -> KernelSet {
        let source = model.metalSource
        lock.lock()
        let cached = waveKernels[source]
        lock.unlock()
        if let cached { return cached }

        let template = try self.source(named: "WaveKernels")
        let library = try self.library(client: template.replacingOccurrences(of: "// WAVELAB_MODEL_SOURCE", with: source))
        let set = KernelSet(
            fft: try fftKernels(in: library),
            nonlinearPass: try pipeline("wl_nonlinear_pass", in: library),
            diagX: try pipeline("wl_diag_xspace", in: library),
            diagK: try pipeline("wl_diag_kspace", in: library),
            seedNoise: try pipeline("wl_seed_noise", in: library),
            seedCompose: try pipeline("wl_seed_compose", in: library),
            poke: try pipeline("wl_poke", in: library)
        )
        lock.lock()
        waveKernels[source] = set
        lock.unlock()
        return set
    }
}
