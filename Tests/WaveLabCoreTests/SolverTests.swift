import XCTest
import simd
@testable import WaveLabCore

/// Shared helpers for tests that drive a `Simulation` directly on the GPU.
enum Lab {
    static let context = try! GPUContext()

    static func simulation(_ model: any WaveModel, shape: LatticeShape, _ values: [String: Double] = [:]) throws -> Simulation {
        let simulation = try Simulation(context: context, model: model, shape: shape)
        simulation.setParameters(parameters(model, values))
        return simulation
    }

    static func parameters(_ model: any WaveModel, _ values: [String: Double] = [:]) -> ParameterValues {
        var p = ParameterValues(defaultsOf: model)
        p.apply(values)
        return p
    }

    static func seeded(_ model: any WaveModel, preset: String, shape: LatticeShape, _ overrides: [String: Double] = [:]) throws -> Simulation {
        let preset = model.preset(id: preset)!
        var p = parameters(model, preset.values)
        p.apply(overrides)
        let simulation = try Simulation(context: context, model: model, shape: shape)
        try simulation.configure(model: model, parameters: p, shape: shape, seed: preset.seed)
        return simulation
    }

    /// A plane wave with integer mode numbers `modes`, and its wavevector squared.
    static func planeWave(_ shape: LatticeShape, modes: [Int]) -> (field: [SIMD2<Float>], k2: Double, phase: [Double]) {
        var field = [SIMD2<Float>](repeating: .zero, count: shape.totalCount)
        var phase = [Double](repeating: 0, count: shape.totalCount)
        var k2 = 0.0
        for d in 0..<shape.rank {
            let k = Double(modes[d]) * Double(shape.dk(axis: d))
            k2 += k * k
        }
        for flat in 0..<shape.totalCount {
            var angle = 0.0
            for d in 0..<shape.rank {
                let k = Double(modes[d]) * Double(shape.dk(axis: d))
                angle += k * Double(shape.coordinate(axis: d, index: shape.axisIndex(flat: flat, axis: d)))
            }
            phase[flat] = angle
            field[flat] = SIMD2(Float(cos(angle)), Float(sin(angle)))
        }
        return (field, k2, phase)
    }

    static func maxError(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>]) -> Float {
        var worst: Float = 0
        for i in 0..<a.count { worst = max(worst, simd_length(a[i] - b[i])) }
        return worst
    }

    static let shapes: [LatticeShape] = [
        LatticeShape(extents: [256], lengths: [8 * .pi]),
        LatticeShape(extents: [64, 32], lengths: [6 * .pi, 5 * .pi]),
        LatticeShape(extents: [16, 32, 8], lengths: [4 * .pi, 4 * .pi, 3 * .pi]),
        LatticeShape(extents: [8, 16, 8, 4], lengths: [3 * .pi, 3 * .pi, 3 * .pi, 2 * .pi])
    ]
    static let modes: [[Int]] = [[3], [3, -2], [1, 2, -1], [1, -1, 2, 1]]
}

final class LinearSolverTests: XCTestCase {
    /// With no nonlinearity a plane wave only turns its phase, by β|k|²t. This
    /// checks the transform, its fused k-space pass and the wavenumber of
    /// every axis, in each rank and with unequal extents.
    func testPlaneWaveDispersionIsExactInEveryRank() throws {
        let beta = 1.3
        for (shape, modes) in zip(Lab.shapes, Lab.modes) {
            let simulation = try Lab.simulation(CubicNLSModel(), shape: shape, ["g": 0, "beta": beta])
            let wave = Lab.planeWave(shape, modes: modes)
            simulation.load(field: wave.field)
            let snapshot = simulation.advance(steps: 40, dt: 0.01)
            let turned = wave.phase.map { angle -> SIMD2<Float> in
                let a = angle - beta * wave.k2 * snapshot.time
                return SIMD2(Float(cos(a)), Float(sin(a)))
            }
            XCTAssertLessThan(Lab.maxError(simulation.readField(), turned), 2e-4, "rank \(shape.rank)")
        }
    }

    /// Free evolution forwards then backwards must return an arbitrary field.
    func testFreeEvolutionIsReversibleInEveryRank() throws {
        for shape in Lab.shapes {
            let simulation = try Lab.simulation(CubicNLSModel(), shape: shape, ["g": 0])
            var field = [SIMD2<Float>](repeating: .zero, count: shape.totalCount)
            for i in 0..<field.count {
                let x = Float(i % 97) * 0.13
                field[i] = SIMD2(sin(x) + 0.5 * cos(2.3 * x), cos(1.7 * x) - 0.3 * sin(x))
            }
            simulation.load(field: field)
            simulation.advance(steps: 8, dt: 0.01)
            simulation.advance(steps: 8, dt: -0.01)
            XCTAssertLessThan(Lab.maxError(simulation.readField(), field), 5e-5, "rank \(shape.rank)")
        }
    }

    /// The Swift mirror of each model's linear operator, which sets the stable
    /// step, must agree with what the GPU applies.
    func testLinearFrequencyMatchesTheKernelForEveryModel() throws {
        let shape = Lab.shapes[1]
        let wave = Lab.planeWave(shape, modes: Lab.modes[1])
        // Free, expanding where the model can: only the linear operator acts.
        let free: [String: [String: Double]] = [
            "cubic_nls": ["g": 0],
            "cosmo_nls": ["g": 0, "g5": 0, "omega": 0, "hubble": 0.3],
            "jeans_gravity": ["G": 0, "cs": 0, "hubble": 0.3]
        ]
        for model in ModelRegistry.standard.models {
            let simulation = try Lab.simulation(model, shape: shape, free[model.id]!)
            simulation.load(field: wave.field)
            let s = simulation.advance(steps: 50, dt: 0.01)
            let expected = model.linearFrequency(k2: wave.k2, simulation.parameters, dimension: shape.rank, time: s.time) * s.mass
            XCTAssertEqual(s.kineticEnergy, expected, accuracy: 1e-4 * expected, model.id)
        }
    }

    func testStableTimeStepScalesWithGridSpacingSquared() throws {
        let coarse = try Lab.simulation(CubicNLSModel(), shape: .standard(dimension: 1, resolution: 256))
        let fine = try Lab.simulation(CubicNLSModel(), shape: .standard(dimension: 1, resolution: 1024))
        XCTAssertEqual(coarse.stableTimeStep() / fine.stableTimeStep(), 16, accuracy: 1e-6)
        // Weideman–Herbst bound for β = 1, with the longest Yoshida stage and the safety factor.
        let dx = Double(coarse.shape.dx(axis: 0))
        XCTAssertEqual(coarse.stableTimeStep(), 0.9 * dx * dx / (Double.pi * 1.7024143839193153), accuracy: 1e-9)
    }

    func testMassKineticEnergyAndSpectrumOfAPlaneWave() throws {
        for (shape, modes) in zip(Lab.shapes, Lab.modes) {
            let beta = 1.3
            let simulation = try Lab.simulation(CubicNLSModel(), shape: shape, ["g": 0, "beta": beta])
            let wave = Lab.planeWave(shape, modes: modes)
            let snapshot = simulation.load(field: wave.field)
            let volume = shape.domainVolume
            XCTAssertEqual(snapshot.mass, volume, accuracy: 1e-4 * volume)
            XCTAssertEqual(snapshot.kineticEnergy, beta * wave.k2 * volume, accuracy: 1e-4 * beta * wave.k2 * volume)

            // All the power sits in the one shell that contains |k|.
            let bin = Int(wave.k2.squareRoot() / snapshot.spectrumMaxK * Double(snapshot.spectrum.count))
            XCTAssertEqual(Double(snapshot.spectrum[bin]), 1.0, accuracy: 1e-4)
            let elsewhere = snapshot.spectrum.enumerated().filter { $0.offset != bin }.map(\.element).max() ?? 0
            XCTAssertLessThan(elsewhere, 1e-4)
        }
    }
}

final class CubicNLSTests: XCTestCase {
    func testBenjaminFeirGrowthConservesEnergyAndMass() throws {
        let simulation = try Lab.seeded(CubicNLSModel(), preset: "akhmediev", shape: .standard(dimension: 1, resolution: 512))
        let start = simulation.snapshot
        var peak = start.maxAmplitude
        var kineticGain = 0.0
        var potentialDrop = 0.0
        var energyDrift = 0.0
        var massDrift = 0.0
        for _ in 0..<60 {
            let s = simulation.advance(by: 0.04)
            peak = max(peak, s.maxAmplitude)
            kineticGain = max(kineticGain, s.kineticEnergy - start.kineticEnergy)
            potentialDrop = min(potentialDrop, s.potentialEnergy - start.potentialEnergy)
            energyDrift = max(energyDrift, s.relativeHamiltonianDrift)
            massDrift = max(massDrift, s.relativeMassDrift)
        }
        XCTAssertGreaterThan(peak, 2.2, "the unstable ripple should grow to more than twice the background")
        XCTAssertGreaterThan(kineticGain, 8.0)
        XCTAssertLessThan(potentialDrop, -8.0)
        XCTAssertLessThan(energyDrift, 5e-5)
        XCTAssertLessThan(massDrift, 2e-5)
    }

    func testPeregrinePeaksNearThreeAndReturns() throws {
        let simulation = try Lab.seeded(CubicNLSModel(), preset: "peregrine", shape: .standard(dimension: 1, resolution: 512))
        var peak = 0.0
        var final = 0.0
        for _ in 0..<75 {
            final = simulation.advance(by: 0.032).maxAmplitude
            peak = max(peak, final)
        }
        XCTAssertGreaterThan(peak, 2.75)
        XCTAssertLessThan(final, 0.72 * peak)
    }

    func testDefocusingStaysFlat() throws {
        let simulation = try Lab.seeded(CubicNLSModel(), preset: "defocusing", shape: .standard(dimension: 1, resolution: 512))
        var peak = 0.0
        for _ in 0..<40 { peak = max(peak, simulation.advance(by: 0.04).maxAmplitude) }
        XCTAssertLessThan(peak, 1.35)
    }

    func testThreeAndFourDimensionsConserve() throws {
        let model = CubicNLSModel()
        for (dimension, resolution) in [(3, 64), (4, 16)] {
            let shape = LatticeShape.standard(dimension: dimension, resolution: resolution)
            let simulation = try Lab.seeded(model, preset: "akhmediev", shape: shape, ["gSat": 0.08])
            let s = simulation.advance(by: 0.07)
            XCTAssertFalse(s.collapsed)
            XCTAssertLessThan(s.relativeHamiltonianDrift, 5e-5, "\(dimension)D")
            XCTAssertLessThan(s.relativeMassDrift, 2e-5, "\(dimension)D")
        }
    }

    /// Halving the step must cut the error by about 2⁴. The lattice is small
    /// so that steps large enough to measure are still below the stable step.
    func testIntegratorIsFourthOrder() throws {
        func field(dt: Double, steps: Int) throws -> [SIMD2<Float>] {
            let simulation = try Lab.seeded(CubicNLSModel(), preset: "akhmediev", shape: .standard(dimension: 1, resolution: 32))
            XCTAssertLessThan(dt, simulation.stableTimeStep(safety: 1))
            simulation.advance(steps: steps, dt: dt)
            return simulation.readField()
        }
        let reference = try field(dt: 0.01, steps: 128)
        let coarse = Lab.maxError(try field(dt: 0.08, steps: 16), reference)
        let fine = Lab.maxError(try field(dt: 0.04, steps: 32), reference)
        let order = log2(Double(coarse) / Double(fine))
        XCTAssertGreaterThan(order, 3.5, "coarse \(coarse), fine \(fine)")
        XCTAssertLessThan(order, 4.8, "coarse \(coarse), fine \(fine)")
    }

    /// A random sea must vary along every axis, not only the first.
    func testNoiseSeedIsIsotropic() throws {
        let shape = LatticeShape.standard(dimension: 3, resolution: 32)
        let simulation = try Lab.seeded(CubicNLSModel(), preset: "noisy_sea", shape: shape, ["eps": 0.2])
        let field = simulation.readField()
        for axis in 0..<3 {
            // Mean squared difference between neighbours along the axis.
            var sum = 0.0
            for flat in 0..<shape.totalCount {
                let next = (shape.axisIndex(flat: flat, axis: axis) + 1) % shape.extents[axis]
                let other = flat & ~((shape.extents[axis] - 1) << shape.shifts[axis]) | (next << shape.shifts[axis])
                sum += Double(simd_length_squared(field[flat] - field[other]))
            }
            XCTAssertGreaterThan(sum / Double(shape.totalCount), 1e-4, "no variation along axis \(axis)")
        }
        // Unit-rms noise scaled by ε: the real part's variance about the background is ε²/2.
        let variance = field.reduce(0.0) { $0 + Double(($1.x - 1) * ($1.x - 1)) } / Double(field.count)
        XCTAssertEqual(variance, 0.02, accuracy: 0.004)
    }
}
