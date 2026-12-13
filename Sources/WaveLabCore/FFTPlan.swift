import Foundation
import Metal

/// Matches `WLPass` in FFTCore.metal.
private struct PassUniforms {
    var axisShift: UInt32
    var log2Length: UInt32
    var log2Fibers: UInt32
    var twiddleShift: UInt32
    var flags: UInt32
    var direction: Float
    var scale: Float
    var pad: UInt32 = 0
}

/// Encodes transforms on one lattice with one client's FFT kernels.
///
/// Every spectral solver goes through this type, so there is one place that
/// knows how a pass over an axis is laid out across threadgroups.
struct FFTPlan {
    /// Coefficients a hook receives. Unbound hooks get zeros.
    static let coefficientCount = 16
    /// log2 of the threads one FFT threadgroup aims for. 256 measured fastest
    /// of 128, 256, 512 and 1024 on Apple silicon (PerformanceTests).
    private static let log2GroupThreads = 8

    let shape: LatticeShape
    let kernels: FFTKernels
    /// `WLLattice` for `shape`.
    let lattice: MTLBuffer
    private let twiddles: MTLBuffer

    init(context: GPUContext, shape: LatticeShape, kernels: FFTKernels) {
        self.shape = shape
        self.kernels = kernels
        self.twiddles = context.twiddles
        var uniforms = shape.uniforms
        self.lattice = context.device.makeBuffer(bytes: &uniforms, length: MemoryLayout<LatticeUniforms>.stride, options: .storageModeShared)!
    }

    /// The same lattice with another client's kernels.
    func with(_ kernels: FFTKernels) -> FFTPlan {
        FFTPlan(shape: shape, kernels: kernels, lattice: lattice, twiddles: twiddles)
    }

    private init(shape: LatticeShape, kernels: FFTKernels, lattice: MTLBuffer, twiddles: MTLBuffer) {
        self.shape = shape
        self.kernels = kernels
        self.lattice = lattice
        self.twiddles = twiddles
    }

    static func padded(_ values: [Float]) -> [Float] {
        precondition(values.count <= coefficientCount, "At most \(coefficientCount) coefficients")
        return values + [Float](repeating: 0, count: coefficientCount - values.count)
    }

    func inverseScale(_ axis: Int) -> Float { 1 / Float(shape.extents[axis]) }

    /// How the fibers along `axis` are grouped: each threadgroup transforms
    /// as many as fit the target thread count, each in its own slice of
    /// threadgroup memory.
    func fiberLayout(axis: Int) -> (logM: Int, log2Fibers: Int, log2FiberCount: Int) {
        let logM = shape.log2Extents[axis]
        let log2FiberCount = shape.log2Extents.reduce(0, +) - logM
        return (logM, min(max(0, Self.log2GroupThreads + 1 - logM), log2FiberCount), log2FiberCount)
    }

    func passUniforms(axis: Int, flags: UInt32, direction: Float, scale: Float) -> [UInt8] {
        let layout = fiberLayout(axis: axis)
        var pass = PassUniforms(axisShift: UInt32(shape.shifts[axis]), log2Length: UInt32(layout.logM), log2Fibers: UInt32(layout.log2Fibers),
                                twiddleShift: UInt32(GPUContext.twiddleLog2 - layout.logM), flags: flags, direction: direction, scale: scale)
        return withUnsafeBytes(of: &pass) { Array($0) }
    }

    func dispatchFibers(_ encoder: MTLComputeCommandEncoder, axis: Int) {
        let layout = fiberLayout(axis: axis)
        let fibersPerGroup = 1 << layout.log2Fibers
        encoder.setThreadgroupMemoryLength(fibersPerGroup * (1 << layout.logM) * MemoryLayout<SIMD2<Float>>.stride, index: 0)
        encoder.dispatchThreadgroups(MTLSize(width: 1 << (layout.log2FiberCount - layout.log2Fibers), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: fibersPerGroup << (layout.logM - 1), height: 1, depth: 1))
    }

    /// Binds what every pass along `axis` needs: the lattice, the pass
    /// uniforms and the twiddle table, at the indices FFTCore.metal uses.
    func bindPass(_ encoder: MTLComputeCommandEncoder, axis: Int, flags: UInt32, direction: Float, scale: Float) {
        var pass = passUniforms(axis: axis, flags: flags, direction: direction, scale: scale)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&pass, length: pass.count, index: 4)
        encoder.setBuffer(twiddles, offset: 0, index: 7)
    }

    /// One pass along `axis`: a plain transform, or with `fused` the forward
    /// transform, the k-space hook and the inverse in one. The offsets, in
    /// bytes, let several fields share one buffer, which a hook then reaches
    /// whole through `aux`.
    func encodePass(_ encoder: MTLComputeCommandEncoder, axis: Int, fused: Bool = false, src: MTLBuffer, srcOffset: Int = 0, dst: MTLBuffer, dstOffset: Int = 0,
                    aux: MTLBuffer? = nil, flags: UInt32 = 0, direction: Float, scale: Float, load: [Float]? = nil, store: [Float]? = nil, kSpace: [Float]? = nil) {
        var zero = [Float](repeating: 0, count: Self.coefficientCount)
        let bytes = Self.coefficientCount * MemoryLayout<Float>.stride
        func bind(_ values: [Float]?, _ index: Int) {
            if var values { encoder.setBytes(&values, length: bytes, index: index) } else { encoder.setBytes(&zero, length: bytes, index: index) }
        }
        encoder.setComputePipelineState(fused ? kernels.fused : kernels.axis)
        encoder.setBuffer(src, offset: srcOffset, index: 0)
        encoder.setBuffer(dst, offset: dstOffset, index: 1)
        encoder.setBuffer(aux ?? src, offset: aux == nil ? srcOffset : 0, index: 2)
        bindPass(encoder, axis: axis, flags: flags, direction: direction, scale: scale)
        bind(load, 5)
        bind(store, 6)
        if fused { bind(kSpace, 8) }
        dispatchFibers(encoder, axis: axis)
    }

    /// dst ← store · F⁻¹ · K · F · load (src): through k-space and back in
    /// 2·rank − 1 passes. The load hook sees `loadFlags` on the first pass,
    /// the k-space hook `kFlags` on the fused pass and the store hook
    /// `storeFlags` on the last. `src` and `dst` may be the same buffer.
    func encodeRoundTrip(_ encoder: MTLComputeCommandEncoder, src: MTLBuffer, dst: MTLBuffer, aux: MTLBuffer? = nil,
                         loadFlags: UInt32 = 0, kFlags: UInt32, storeFlags: UInt32 = 0,
                         load: [Float]? = nil, kSpace: [Float]?, store: [Float]? = nil) {
        let last = shape.rank - 1
        if last == 0 {
            encodePass(encoder, axis: 0, fused: true, src: src, dst: dst, aux: aux, flags: loadFlags | kFlags | storeFlags,
                       direction: 1, scale: inverseScale(0), load: load, store: store, kSpace: kSpace)
            return
        }
        encodePass(encoder, axis: 0, src: src, dst: dst, aux: aux, flags: loadFlags, direction: 1, scale: 1, load: load)
        for d in 1..<last where last > 1 {
            encodePass(encoder, axis: d, src: dst, dst: dst, aux: aux, direction: 1, scale: 1)
        }
        encodePass(encoder, axis: last, fused: true, src: dst, dst: dst, aux: aux, flags: kFlags, direction: 1, scale: inverseScale(last), kSpace: kSpace)
        for d in stride(from: last - 1, to: 0, by: -1) {
            encodePass(encoder, axis: d, src: dst, dst: dst, aux: aux, direction: -1, scale: inverseScale(d))
        }
        encodePass(encoder, axis: 0, src: dst, dst: dst, aux: aux, flags: storeFlags, direction: -1, scale: inverseScale(0), store: store)
    }

    /// A transform of every axis, forward (to bit-reversed k-space) or inverse.
    func encodeTransform(_ encoder: MTLComputeCommandEncoder, src: MTLBuffer, dst: MTLBuffer, forward: Bool, normalized: Bool) {
        let axes = forward ? Array(0..<shape.rank) : Array((0..<shape.rank).reversed())
        for (index, d) in axes.enumerated() {
            encodePass(encoder, axis: d, src: index == 0 ? src : dst, dst: dst, direction: forward ? 1 : -1, scale: normalized ? inverseScale(d) : 1)
        }
    }
}
