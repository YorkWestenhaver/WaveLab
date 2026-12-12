import Foundation
import Metal
import simd

// Uniform layouts matching Kernels.metal.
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

private struct DiagUniforms {
    var invBinWidth: Float
    var gradientWeight: Float
    var flags: UInt32
    var highK2: Float
}

private struct SeedUniforms {
    var kind: UInt32
    var seed: UInt32
    var noiseScale: Float
    var pad: UInt32 = 0
}

private struct PokeUniforms {
    var center: SIMD4<Float>
    var width: Float
    var amplitude: Float
    var phaseKick: Float
    var pad: Float = 0
}

private enum PassFlag {
    static let loadNonlinear: UInt32 = 1
    static let loadAuxSource: UInt32 = 2
    static let storeNonlinear: UInt32 = 4
    static let linear: UInt32 = 8
    static let auxFilter: UInt32 = 16
    static let diagGradient: UInt32 = 32
    static let diagDensity: UInt32 = 64
}

/// One field on one lattice, advanced on the GPU by a fourth-order symplectic
/// split step (Yoshida composition of Strang steps).
///
/// Cost per step is O(N log N): three linear stages, each 2·rank − 1 passes
/// over the field, with the nonlinear phase folded into the first load. A
/// model with a non-local field adds one more FFT round trip per stage.
///
/// Not thread-safe. Tests drive it directly; the app drives it through
/// `SimulationRunner`, which confines it to one queue.
public final class Simulation {
    public static let spectrumBins = 48
    private static let kColumns = spectrumBins + 2
    private static let coefficientCount = 16
    private static let rowsPerChunk = 1024
    /// log2 of the threads one FFT threadgroup aims for. 256 measured fastest
    /// of 128, 256, 512 and 1024 on Apple silicon (PerformanceTests).
    private static let log2GroupThreads = 8

    public let context: GPUContext
    public private(set) var model: any WaveModel
    public private(set) var shape: LatticeShape
    public private(set) var parameters: ParameterValues
    public private(set) var time: Double = 0
    public private(set) var stepCount = 0
    public private(set) var isCollapsed = false
    public private(set) var snapshot = DiagnosticsSnapshot()

    /// The field counts as under-resolved once this fraction of its mass sits
    /// at grid scale, and as collapsed when that happens under a peak at least
    /// `collapsePeakRatio` times the reference amplitude.
    public var resolutionLimit = 1e-3
    public var collapsePeakRatio = 4.0
    /// Upper edge of the radial spectrum histogram.
    public var spectrumMaxK = 3.6

    private var kernels: KernelSet
    private var lattice: MTLBuffer!
    private var psi: MTLBuffer!
    private var work: MTLBuffer!
    private var aux: MTLBuffer?
    private var gradientDensity: MTLBuffer!
    private var potentialDensity: MTLBuffer!
    private var xPartials: MTLBuffer!
    private var kRows: MTLBuffer!
    private var kChunks: MTLBuffer!
    private var blockCount = 1
    private var chunkCount = 1
    private var revision: UInt64 = 0
    private var initialHamiltonian = 0.0
    private var initialMass = 0.0

    // Yoshida weights: three Strang steps of length w1, w0, w1.
    private static let yoshida: [Double] = {
        let c = cbrt(2.0)
        let w1 = 1.0 / (2.0 - c)
        return [w1, -c / (2.0 - c), w1]
    }()

    public init(context: GPUContext, model: any WaveModel, shape: LatticeShape? = nil) throws {
        self.context = context
        self.model = model
        self.parameters = ParameterValues(defaultsOf: model)
        self.kernels = try context.kernels(for: model)
        self.shape = shape ?? .standard(dimension: model.supportedDimensions[0])
        allocate()
    }

    public var renderState: RenderState {
        RenderState(shape: shape, field: psi, gradientDensity: gradientDensity, potentialDensity: potentialDensity, revision: revision)
    }

    // MARK: - Setup

    private func allocate() {
        let device = context.device
        let n = shape.totalCount
        let complexBytes = n * MemoryLayout<SIMD2<Float>>.stride
        var uniforms = shape.uniforms
        lattice = device.makeBuffer(bytes: &uniforms, length: MemoryLayout<LatticeUniforms>.stride, options: .storageModeShared)!
        psi = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        work = device.makeBuffer(length: complexBytes, options: .storageModeShared)!
        aux = model.usesAuxField ? device.makeBuffer(length: complexBytes, options: .storageModeShared)! : nil

        // The per-site densities are only drawn in 1D.
        let densityBytes = (shape.rank == 1 ? n : 1) * MemoryLayout<Float>.stride
        gradientDensity = device.makeBuffer(length: densityBytes, options: .storageModeShared)!
        potentialDensity = device.makeBuffer(length: densityBytes, options: .storageModeShared)!

        blockCount = (n + 255) / 256
        xPartials = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
        let fibers = n >> shape.log2Extents[shape.rank - 1]
        chunkCount = (fibers + Self.rowsPerChunk - 1) / Self.rowsPerChunk
        kRows = device.makeBuffer(length: fibers * Self.kColumns * MemoryLayout<Float>.stride, options: .storageModeShared)!
        kChunks = device.makeBuffer(length: chunkCount * Self.kColumns * MemoryLayout<Float>.stride, options: .storageModeShared)!
    }

    /// Switches model, parameters and lattice, and builds the initial field
    /// on the GPU from the model's seed.
    @discardableResult
    public func configure(model newModel: any WaveModel, parameters newParameters: ParameterValues, shape newShape: LatticeShape,
                          seed: UInt32, noiseSeed: UInt32 = 1) throws -> DiagnosticsSnapshot {
        precondition(newModel.supportedDimensions.contains(newShape.rank), "\(newModel.id) does not support rank \(newShape.rank)")
        let newKernels = try context.kernels(for: newModel)
        let needsAllocation = newShape != shape || newModel.usesAuxField != (aux != nil)
        model = newModel
        kernels = newKernels
        parameters = newParameters
        shape = newShape
        if needsAllocation { allocate() }

        var seedValues = padded(model.seedParameters(parameters, shape: shape, seed: seed))
        var uniforms = SeedUniforms(kind: seed, seed: noiseSeed, noiseScale: 0)

        if model.seedUsesNoise(seed, dimension: shape.rank) {
            // Random field: fill the spectrum, transform back, measure its rms.
            let (commands, encoder) = beginCommands()
            encoder.setComputePipelineState(kernels.seedNoise)
            encoder.setBuffer(work, offset: 0, index: 0)
            encoder.setBuffer(lattice, offset: 0, index: 3)
            encoder.setBytes(&uniforms, length: MemoryLayout<SeedUniforms>.stride, index: 4)
            encoder.setBytes(&seedValues, length: seedValues.count * MemoryLayout<Float>.stride, index: 5)
            dispatchSites(encoder, kernels.seedNoise)
            for d in 0..<shape.rank {
                encodeTransform(encoder, kernels.fftAxis, axis: d, src: work, dst: work, flags: 0, direction: -1, scale: 1)
            }
            encoder.setComputePipelineState(kernels.sumSquares)
            encoder.setBuffer(work, offset: 0, index: 0)
            encoder.setBuffer(xPartials, offset: 0, index: 1)
            encoder.setBuffer(lattice, offset: 0, index: 3)
            dispatchBlocks(encoder)
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()

            let partials = xPartials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
            var sum = 0.0
            for b in 0..<blockCount { sum += Double(partials[b].x) }
            let meanSquare = sum / Double(shape.totalCount)
            uniforms.noiseScale = meanSquare > 0 ? Float(1.0 / meanSquare.squareRoot()) : 0
        }

        let (commands, encoder) = beginCommands()
        encoder.setComputePipelineState(kernels.seedCompose)
        encoder.setBuffer(work, offset: 0, index: 0)
        encoder.setBuffer(psi, offset: 0, index: 1)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<SeedUniforms>.stride, index: 4)
        encoder.setBytes(&seedValues, length: seedValues.count * MemoryLayout<Float>.stride, index: 5)
        dispatchSites(encoder, kernels.seedCompose)
        return restart(commands, encoder)
    }

    /// Replaces the field with one supplied by the caller and restarts time.
    @discardableResult
    public func load(field: [SIMD2<Float>]) -> DiagnosticsSnapshot {
        precondition(field.count == shape.totalCount, "Field size must match the lattice")
        field.withUnsafeBytes { psi.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let (commands, encoder) = beginCommands()
        return restart(commands, encoder)
    }

    /// Changes parameters without touching the field. The conservation
    /// baseline moves with them: a new coupling is a new Hamiltonian.
    @discardableResult
    public func setParameters(_ newParameters: ParameterValues) -> DiagnosticsSnapshot {
        parameters = newParameters
        return measure(rebaseline: true)
    }

    private func restart(_ commands: MTLCommandBuffer, _ encoder: MTLComputeCommandEncoder) -> DiagnosticsSnapshot {
        time = 0
        stepCount = 0
        isCollapsed = false
        revision &+= 1
        encodeDiagnostics(encoder, auxIsCurrent: false)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return finishFrame(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime, rebaseline: true)
    }

    private func measure(rebaseline: Bool) -> DiagnosticsSnapshot {
        let (commands, encoder) = beginCommands()
        encodeDiagnostics(encoder, auxIsCurrent: false)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return finishFrame(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime, rebaseline: rebaseline)
    }

    // MARK: - Stepping

    /// The largest step that keeps the split step free of resonances.
    ///
    /// A split-step scheme on a background is unstable for lattice modes whose
    /// linear phase turns by more than π within one stage (Weideman and
    /// Herbst, 1986). The longest Yoshida stage is 1.70 steps, so the bound is
    /// ω(k_max) · 1.70 · dt < π. It scales as the grid spacing squared, and it
    /// relaxes as an expanding box redshifts the lattice.
    public func stableTimeStep(safety: Double = 0.9) -> Double {
        var k2 = 0.0
        for d in 0..<shape.rank {
            let k = Double.pi / Double(shape.dx(axis: d))
            k2 += k * k
        }
        let rate = abs(model.linearFrequency(k2: k2, parameters, dimension: shape.rank, time: time))
        let longestStage = Self.yoshida.map(abs).max()!
        return rate > 0 ? safety * Double.pi / (rate * longestStage) : .infinity
    }

    /// Advances by `duration` (negative runs backwards) in the fewest stable
    /// steps, at most `maxSteps`. Returns nil once collapsed.
    public func makeFrame(duration: Double, maxSteps: Int) -> (commands: MTLCommandBuffer, steps: Int)? {
        guard duration != 0, maxSteps > 0 else { return nil }
        let stable = stableTimeStep()
        let needed = (abs(duration) / stable).rounded(.up)
        let steps = Int(min(max(needed, 1), Double(maxSteps)))
        // When the cap bites, take full stable steps and cover less time.
        let dt = needed <= Double(maxSteps) ? duration / Double(steps) : (duration < 0 ? -stable : stable)
        guard let commands = makeFrame(steps: steps, dt: dt) else { return nil }
        return (commands, steps)
    }

    /// Advances by `duration` in stable steps and waits for the result.
    @discardableResult
    public func advance(by duration: Double) -> DiagnosticsSnapshot {
        var remaining = duration
        while abs(remaining) > 1e-12, !isCollapsed {
            let before = time
            guard let frame = makeFrame(duration: remaining, maxSteps: 256) else { break }
            frame.commands.commit()
            frame.commands.waitUntilCompleted()
            finishFrame(gpuSeconds: frame.commands.gpuEndTime - frame.commands.gpuStartTime)
            remaining -= time - before
        }
        return snapshot
    }

    /// Encodes `steps` steps of size `dt` (negative runs time backwards) and
    /// the diagnostics into one command buffer. Returns nil once collapsed.
    /// Commit it, and call `finishFrame` with its GPU time after it completes.
    public func makeFrame(steps: Int, dt: Double) -> MTLCommandBuffer? {
        guard steps > 0, dt != 0, !isCollapsed else { return nil }
        let (commands, encoder) = beginCommands()
        let law = model.scaleFactor(parameters)
        let usesAux = model.usesAuxField
        func coefficients(_ t0: Double, _ t1: Double) -> [Float] {
            padded(model.coefficients(parameters, dimension: shape.rank, weight: ScaleWeight(law, from: t0, to: t1)))
        }

        // Each Strang step is N(h/2) L(h) N(h/2). Adjacent half steps of N
        // cover one contiguous interval and are applied as a single pass.
        var t = time
        var nonlinearStart = t
        for step in 0..<steps {
            for (j, weight) in Self.yoshida.enumerated() {
                let h = weight * dt
                let before = coefficients(nonlinearStart, t + 0.5 * h)
                let linear = coefficients(t, t + h)
                let isLast = step == steps - 1 && j == Self.yoshida.count - 1
                if usesAux { encodeAuxSolve(encoder, before) }
                let after = (isLast && !usesAux) ? coefficients(t + 0.5 * h, t + h) : nil
                encodeLinearStage(encoder, before: before, linear: linear, after: after)
                nonlinearStart = t + 0.5 * h
                t += h
            }
        }
        if usesAux {
            // The field the last half step needs depends on the whole updated
            // state, so it cannot ride on a store.
            var last = coefficients(nonlinearStart, t)
            encodeAuxSolve(encoder, last)
            encoder.setComputePipelineState(kernels.nonlinearPass)
            encoder.setBuffer(psi, offset: 0, index: 0)
            encoder.setBuffer(aux, offset: 0, index: 2)
            encoder.setBuffer(lattice, offset: 0, index: 3)
            encoder.setBytes(&last, length: last.count * MemoryLayout<Float>.stride, index: 5)
            dispatchSites(encoder, kernels.nonlinearPass)
        }

        time += Double(steps) * dt
        stepCount += steps
        revision &+= 1
        // A phase rotation leaves the density, and so the non-local field, unchanged.
        encodeDiagnostics(encoder, auxIsCurrent: true)
        encoder.endEncoding()
        return commands
    }

    /// Reads the diagnostics a completed frame left behind.
    @discardableResult
    public func finishFrame(gpuSeconds: Double, rebaseline: Bool = false) -> DiagnosticsSnapshot {
        let partials = xPartials.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
        var massSum = 0.0
        var potentialSum = 0.0
        var peak: Float = 0
        var finite = true
        for b in 0..<blockCount {
            let v = partials[b]
            massSum += Double(v.x)
            potentialSum += Double(v.y)
            if v.z.isFinite { peak = max(peak, v.z) } else { finite = false }
        }

        let chunks = kChunks.contents().bindMemory(to: Float.self, capacity: chunkCount * Self.kColumns)
        var columns = [Double](repeating: 0, count: Self.kColumns)
        for c in 0..<chunkCount {
            for j in 0..<Self.kColumns { columns[j] += Double(chunks[c * Self.kColumns + j]) }
        }

        let n = Double(shape.totalCount)
        var s = DiagnosticsSnapshot()
        s.time = time
        s.stepCount = stepCount
        s.mass = massSum * shape.cellVolume
        s.potentialEnergy = potentialSum * shape.cellVolume
        // Parseval for an unnormalised forward transform: Σ_x |f|² ΔV = (V / N²) Σ_k |f̂|².
        s.kineticEnergy = columns[0] * shape.domainVolume / (n * n)
        s.maxAmplitude = Double(peak)
        s.referenceAmplitude = model.referenceAmplitude(parameters)
        s.scaleFactor = model.scaleFactor(parameters).a(time)
        s.dimension = shape.rank
        s.gridScaleFraction = massSum > 0 ? columns[1] / (n * massSum) : 0
        s.spectrum = columns[2...].map { Float(max($0, 0).squareRoot() / n) }
        s.spectrumMaxK = spectrumMaxK
        s.gpuMilliseconds = max(0, gpuSeconds) * 1000

        if rebaseline {
            initialHamiltonian = s.hamiltonian
            initialMass = s.mass
        }
        s.initialHamiltonian = initialHamiltonian
        s.initialMass = initialMass
        // A peak that has narrowed to the grid spacing cannot be followed further.
        let peaked = s.maxAmplitude > collapsePeakRatio * max(s.referenceAmplitude, 1e-3)
        if !finite || !s.hamiltonian.isFinite || (peaked && s.gridScaleFraction > resolutionLimit) {
            isCollapsed = true
        }
        s.collapsed = isCollapsed
        snapshot = s
        return s
    }

    /// Steps and waits for the result.
    @discardableResult
    public func advance(steps: Int, dt: Double) -> DiagnosticsSnapshot {
        guard let commands = makeFrame(steps: steps, dt: dt) else { return snapshot }
        commands.commit()
        commands.waitUntilCompleted()
        return finishFrame(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime)
    }

    /// Adds a Gaussian pulse in phase with the local field.
    @discardableResult
    public func poke(center: SIMD4<Float>, amplitude: Float, width: Float, phaseKick: Float) -> DiagnosticsSnapshot {
        var uniforms = PokeUniforms(center: center, width: max(width, 0.08), amplitude: amplitude, phaseKick: phaseKick)
        let (commands, encoder) = beginCommands()
        encoder.setComputePipelineState(kernels.poke)
        encoder.setBuffer(psi, offset: 0, index: 0)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&uniforms, length: MemoryLayout<PokeUniforms>.stride, index: 4)
        dispatchSites(encoder, kernels.poke)
        isCollapsed = false
        revision &+= 1
        encodeDiagnostics(encoder, auxIsCurrent: false)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        // The pulse adds energy from outside, so conservation restarts here.
        return finishFrame(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime, rebaseline: true)
    }

    /// Copies the field out of GPU memory. Call only when no frame is in flight.
    public func readField() -> [SIMD2<Float>] {
        let pointer = psi.contents().bindMemory(to: SIMD2<Float>.self, capacity: shape.totalCount)
        return Array(UnsafeBufferPointer(start: pointer, count: shape.totalCount))
    }

    // MARK: - Encoding

    private func beginCommands() -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
        let commands = context.queue.makeCommandBuffer()!
        return (commands, commands.makeComputeCommandEncoder()!)
    }

    private func padded(_ values: [Float]) -> [Float] {
        precondition(values.count <= Self.coefficientCount, "A model may use at most \(Self.coefficientCount) coefficients")
        return values + [Float](repeating: 0, count: Self.coefficientCount - values.count)
    }

    private func dispatchSites(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState) {
        let width = min(256, pipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: shape.totalCount, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    private func dispatchBlocks(_ encoder: MTLComputeCommandEncoder) {
        encoder.dispatchThreadgroups(MTLSize(width: blockCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// One FFT pass along `axis`. Every threadgroup transforms as many fibers
    /// as fit the target thread count, each in its own slice of threadgroup memory.
    private func encodeTransform(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, axis: Int,
                                 src: MTLBuffer, dst: MTLBuffer, flags: UInt32, direction: Float, scale: Float,
                                 load: [Float]? = nil, store: [Float]? = nil, kSpace: [Float]? = nil) {
        let logM = shape.log2Extents[axis]
        let log2FiberCount = shape.log2Extents.reduce(0, +) - logM
        let log2Fibers = min(max(0, Self.log2GroupThreads + 1 - logM), log2FiberCount)
        var pass = PassUniforms(
            axisShift: UInt32(shape.shifts[axis]),
            log2Length: UInt32(logM),
            log2Fibers: UInt32(log2Fibers),
            twiddleShift: UInt32(GPUContext.twiddleLog2 - logM),
            flags: flags,
            direction: direction,
            scale: scale
        )
        var zero = [Float](repeating: 0, count: Self.coefficientCount)
        let bytes = Self.coefficientCount * MemoryLayout<Float>.stride
        func bind(_ values: [Float]?, _ index: Int) {
            if var values { encoder.setBytes(&values, length: bytes, index: index) } else { encoder.setBytes(&zero, length: bytes, index: index) }
        }

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBuffer(aux ?? psi, offset: 0, index: 2)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&pass, length: MemoryLayout<PassUniforms>.stride, index: 4)
        bind(load, 5)
        bind(store, 6)
        encoder.setBuffer(context.twiddles, offset: 0, index: 7)
        if pipeline === kernels.fftFused { bind(kSpace, 8) }
        dispatchFibers(encoder, logM: logM, log2Fibers: log2Fibers, log2FiberCount: log2FiberCount)
    }

    private func dispatchFibers(_ encoder: MTLComputeCommandEncoder, logM: Int, log2Fibers: Int, log2FiberCount: Int) {
        let fibersPerGroup = 1 << log2Fibers
        encoder.setThreadgroupMemoryLength(fibersPerGroup * (1 << logM) * MemoryLayout<SIMD2<Float>>.stride, index: 0)
        encoder.dispatchThreadgroups(MTLSize(width: 1 << (log2FiberCount - log2Fibers), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: fibersPerGroup << (logM - 1), height: 1, depth: 1))
    }

    private func inverseScale(_ axis: Int) -> Float { 1 / Float(shape.extents[axis]) }

    /// ψ ← N_after · L · N_before ψ, where L is diagonal in k and the N are
    /// diagonal in x.
    private func encodeLinearStage(_ encoder: MTLComputeCommandEncoder, before: [Float], linear: [Float], after: [Float]?) {
        let last = shape.rank - 1
        let storeFlag = after == nil ? 0 : PassFlag.storeNonlinear
        if last == 0 {
            encodeTransform(encoder, kernels.fftFused, axis: 0, src: psi, dst: psi,
                            flags: PassFlag.loadNonlinear | PassFlag.linear | storeFlag, direction: 1, scale: inverseScale(0),
                            load: before, store: after, kSpace: linear)
            return
        }
        encodeTransform(encoder, kernels.fftAxis, axis: 0, src: psi, dst: psi, flags: PassFlag.loadNonlinear, direction: 1, scale: 1, load: before)
        for d in 1..<last where last > 1 {
            encodeTransform(encoder, kernels.fftAxis, axis: d, src: psi, dst: psi, flags: 0, direction: 1, scale: 1)
        }
        encodeTransform(encoder, kernels.fftFused, axis: last, src: psi, dst: psi, flags: PassFlag.linear, direction: 1,
                        scale: inverseScale(last), kSpace: linear)
        for d in stride(from: last - 1, to: 0, by: -1) {
            encodeTransform(encoder, kernels.fftAxis, axis: d, src: psi, dst: psi, flags: 0, direction: -1, scale: inverseScale(d))
        }
        encodeTransform(encoder, kernels.fftAxis, axis: 0, src: psi, dst: psi, flags: storeFlag, direction: -1, scale: inverseScale(0), store: after)
    }

    /// aux ← filter ⊛ source(|ψ|²), e.g. the Poisson solve.
    private func encodeAuxSolve(_ encoder: MTLComputeCommandEncoder, _ c: [Float]) {
        guard let aux else { return }
        let last = shape.rank - 1
        if last == 0 {
            encodeTransform(encoder, kernels.fftFused, axis: 0, src: psi, dst: aux,
                            flags: PassFlag.loadAuxSource | PassFlag.auxFilter, direction: 1, scale: inverseScale(0), load: c, kSpace: c)
            return
        }
        encodeTransform(encoder, kernels.fftAxis, axis: 0, src: psi, dst: aux, flags: PassFlag.loadAuxSource, direction: 1, scale: 1, load: c)
        for d in 1..<last where last > 1 {
            encodeTransform(encoder, kernels.fftAxis, axis: d, src: aux, dst: aux, flags: 0, direction: 1, scale: 1)
        }
        encodeTransform(encoder, kernels.fftFused, axis: last, src: aux, dst: aux, flags: PassFlag.auxFilter, direction: 1,
                        scale: inverseScale(last), kSpace: c)
        for d in stride(from: last - 1, through: 0, by: -1) {
            encodeTransform(encoder, kernels.fftAxis, axis: d, src: aux, dst: aux, flags: 0, direction: -1, scale: inverseScale(d))
        }
    }

    /// Mass, energies, peak and radial spectrum. One x-space reduction and one
    /// forward transform whose last axis is reduced without being written back.
    private func encodeDiagnostics(_ encoder: MTLComputeCommandEncoder, auxIsCurrent: Bool) {
        let law = model.scaleFactor(parameters)
        var rates = padded(model.coefficients(parameters, dimension: shape.rank, weight: ScaleWeight(law, at: time)))
        if model.usesAuxField && !auxIsCurrent { encodeAuxSolve(encoder, rates) }

        let last = shape.rank - 1
        // Grid scale: beyond two thirds of the smallest axis Nyquist wavenumber.
        let nyquist = (0..<shape.rank).map { Double.pi / Double(shape.dx(axis: $0)) }.min()!
        var diag = DiagUniforms(
            invBinWidth: Float(Double(Self.spectrumBins) / spectrumMaxK),
            gradientWeight: Float(model.gradientWeight(parameters)),
            flags: last == 0 ? (PassFlag.diagGradient | PassFlag.diagDensity) : 0,
            highK2: Float(pow(2.0 / 3.0 * nyquist, 2))
        )
        let rateBytes = rates.count * MemoryLayout<Float>.stride

        encoder.setComputePipelineState(kernels.diagX)
        encoder.setBuffer(psi, offset: 0, index: 0)
        encoder.setBuffer(xPartials, offset: 0, index: 1)
        encoder.setBuffer(aux ?? psi, offset: 0, index: 2)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&rates, length: rateBytes, index: 5)
        encoder.setBytes(&diag, length: MemoryLayout<DiagUniforms>.stride, index: 8)
        encoder.setBuffer(potentialDensity, offset: 0, index: 9)
        dispatchBlocks(encoder)

        var source: MTLBuffer = psi
        if last > 0 {
            encodeTransform(encoder, kernels.fftAxis, axis: 0, src: psi, dst: work, flags: 0, direction: 1, scale: 1)
            for d in 1..<last where last > 1 {
                encodeTransform(encoder, kernels.fftAxis, axis: d, src: work, dst: work, flags: 0, direction: 1, scale: 1)
            }
            source = work
        }

        let logM = shape.log2Extents[last]
        let log2FiberCount = shape.log2Extents.reduce(0, +) - logM
        let log2Fibers = min(max(0, Self.log2GroupThreads + 1 - logM), log2FiberCount)
        var pass = PassUniforms(axisShift: UInt32(shape.shifts[last]), log2Length: UInt32(logM), log2Fibers: UInt32(log2Fibers),
                                twiddleShift: UInt32(GPUContext.twiddleLog2 - logM), flags: 0, direction: 1, scale: inverseScale(last))
        encoder.setComputePipelineState(kernels.diagK)
        encoder.setBuffer(source, offset: 0, index: 0)
        encoder.setBuffer(kRows, offset: 0, index: 1)
        encoder.setBuffer(lattice, offset: 0, index: 3)
        encoder.setBytes(&pass, length: MemoryLayout<PassUniforms>.stride, index: 4)
        encoder.setBytes(&rates, length: rateBytes, index: 5)
        encoder.setBuffer(context.twiddles, offset: 0, index: 7)
        encoder.setBytes(&diag, length: MemoryLayout<DiagUniforms>.stride, index: 8)
        encoder.setBuffer(gradientDensity, offset: 0, index: 9)
        dispatchFibers(encoder, logM: logM, log2Fibers: log2Fibers, log2FiberCount: log2FiberCount)

        var dims = SIMD4<UInt32>(UInt32(1 << log2FiberCount), UInt32(Self.kColumns), UInt32(Self.rowsPerChunk), 0)
        encoder.setComputePipelineState(kernels.reduceRows)
        encoder.setBuffer(kRows, offset: 0, index: 0)
        encoder.setBuffer(kChunks, offset: 0, index: 1)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 2)
        encoder.dispatchThreads(MTLSize(width: Self.kColumns, height: chunkCount, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: Self.kColumns, height: 1, depth: 1))
    }
}
