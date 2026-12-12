import XCTest
import simd
@testable import WaveLabCore

final class ScaleFactorTests: XCTestCase {
    /// The closed-form integrals against a numerical quadrature.
    func testIntegralsMatchQuadrature() {
        let laws: [ScaleFactor] = [.flat, .deSitter(hubble: 0.3), .matterDominated(hubble: 0.4), .powerLaw(rate: 0.5, exponent: 0.5)]
        for law in laws {
            for power in [-6.0, -2.0, -1.5, -1.0, 0.0, 2.0] {
                for (t0, t1) in [(0.0, 0.004), (1.0, 3.0), (2.0, 1.5)] {
                    let n = 4000
                    let h = (t1 - t0) / Double(n)
                    var sum = 0.0
                    for i in 0..<n { sum += pow(law.a(t0 + (Double(i) + 0.5) * h), power) }
                    let exact = law.integral(power: power, from: t0, to: t1)
                    XCTAssertEqual(exact, sum * h, accuracy: 1e-6 * max(1, abs(exact)), "\(law) a^\(power) over \(t0)...\(t1)")
                }
            }
        }
    }

    func testMatterDominatedHubbleRate() {
        let law = ScaleFactor.matterDominated(hubble: 0.4)
        let h = 1e-6
        XCTAssertEqual((law.a(h) - law.a(-h)) / (2 * h), 0.4, accuracy: 1e-6)
    }
}

final class CosmologicalNLSTests: XCTestCase {
    let model = CosmologicalNLSModel()

    /// A displaced ground state of the cavity oscillates at √2·Ω.
    func testCavityOscillatesAtRootTwoOmega() throws {
        let omega = 0.6
        let shape = LatticeShape.standard(dimension: 1, resolution: 512)
        let simulation = try Lab.simulation(model, shape: shape, ["g": 0, "g5": 0, "omega": omega, "hubble": 0])
        let sigma2 = 2.0.squareRoot() / omega
        let x0 = 2.0
        var field = [SIMD2<Float>](repeating: .zero, count: shape.totalCount)
        for i in 0..<shape.totalCount {
            let x = Double(shape.coordinate(axis: 0, index: i))
            field[i] = SIMD2(Float(exp(-(x - x0) * (x - x0) / (2 * sigma2))), 0)
        }
        simulation.load(field: field)

        func centre() -> Double {
            let f = simulation.readField()
            var moment = 0.0
            var mass = 0.0
            for i in 0..<f.count {
                let rho = Double(simd_length_squared(f[i]))
                moment += rho * Double(shape.coordinate(axis: 0, index: i))
                mass += rho
            }
            return moment / mass
        }

        let period = 2 * Double.pi / (2.0.squareRoot() * omega)
        let half = simulation.advance(by: 0.5 * period)
        XCTAssertEqual(centre(), -x0, accuracy: 0.02, "half a period should put the packet on the other side")
        simulation.advance(by: 0.5 * period)
        XCTAssertEqual(centre(), x0, accuracy: 0.02, "a full period should bring it back")
        XCTAssertLessThan(half.relativeHamiltonianDrift, 1e-5)
    }

    /// In an expanding box a free plane wave's phase is k² ∫ a⁻² dt.
    func testExpansionRedshiftsTheDispersionPhase() throws {
        let hubble = 0.4
        for (shape, modes) in zip(Lab.shapes.prefix(3), Lab.modes) {
            let simulation = try Lab.simulation(model, shape: shape, ["g": 0, "g5": 0, "omega": 0, "hubble": hubble])
            let wave = Lab.planeWave(shape, modes: modes)
            simulation.load(field: wave.field)
            let snapshot = simulation.advance(steps: 100, dt: 0.01)
            let integral = (1 - exp(-2 * hubble * snapshot.time)) / (2 * hubble)
            let expected = wave.phase.map { angle -> SIMD2<Float> in
                let a = angle - wave.k2 * integral
                return SIMD2(Float(cos(a)), Float(sin(a)))
            }
            XCTAssertLessThan(Lab.maxError(simulation.readField(), expected), 3e-4, "rank \(shape.rank)")
            XCTAssertEqual(snapshot.scaleFactor, exp(hubble * snapshot.time), accuracy: 1e-9)
            XCTAssertEqual(snapshot.physicalMaxAmplitude, pow(snapshot.scaleFactor, -0.5 * Double(shape.rank)), accuracy: 1e-4)
            XCTAssertLessThan(snapshot.relativeMassDrift, 1e-5, "comoving mass is conserved")
        }
    }

    /// Fast expansion leaves fewer e-folds of growth than the seed needs;
    /// slow expansion leaves plenty.
    func testExpansionRateDecidesWhetherARogueWaveForms() throws {
        func peakRatio(preset: String) throws -> (Double, Double) {
            let simulation = try Lab.seeded(model, preset: preset, shape: .standard(dimension: 1, resolution: 512))
            var peak = 0.0
            for _ in 0..<150 { peak = max(peak, simulation.advance(by: 0.04).peakRatio) }
            return (peak, model.growthBudget(simulation.parameters, dimension: 1))
        }
        let (fast, fastBudget) = try peakRatio(preset: "ds_frozen")
        let (slow, slowBudget) = try peakRatio(preset: "ds_hubble")
        XCTAssertLessThan(fastBudget, 2)
        XCTAssertGreaterThan(slowBudget, 20)
        // The seed is a 16% ripple; with under two e-folds it cannot double the background.
        XCTAssertLessThan(fast, 1 + 0.17 * exp(fastBudget))
        XCTAssertLessThan(fast, 2.0)
        XCTAssertGreaterThan(slow, 2.2)
    }

    /// The step is symmetric in time even with time-dependent coefficients.
    func testExpandingEvolutionIsReversible() throws {
        let simulation = try Lab.seeded(model, preset: "ds_hubble", shape: .standard(dimension: 1, resolution: 512))
        let start = simulation.readField()
        let dt = 0.9 * simulation.stableTimeStep()
        for _ in 0..<10 { simulation.advance(steps: 150, dt: dt) }
        XCTAssertGreaterThan(Lab.maxError(simulation.readField(), start), 0.1, "the field should have moved")
        var back = simulation.snapshot
        for _ in 0..<10 { back = simulation.advance(steps: 150, dt: -dt) }
        XCTAssertEqual(back.time, 0, accuracy: 1e-9)
        XCTAssertLessThan(Lab.maxError(simulation.readField(), start), 2e-3)
    }

    /// With time-dependent coefficients the composition is still fourth order.
    func testExpandingIntegratorIsFourthOrder() throws {
        func field(dt: Double, steps: Int) throws -> [SIMD2<Float>] {
            let simulation = try Lab.seeded(model, preset: "ds_hubble", shape: .standard(dimension: 1, resolution: 32), ["hubble": 0.3])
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

    func testCriticalWavenumberScalesWithExpansion() {
        // k_c ∝ a^(1 − d/2): wider in 1D, fixed in 2D, narrower in 3D.
        let p = Lab.parameters(model, ["g": 2, "g5": 0, "hubble": 0.5, "A": 1])
        let t = 2.0
        let a = exp(0.5 * t)
        for d in 1...3 {
            let ratio = model.criticalWavenumber(p, dimension: d, time: t) / model.criticalWavenumber(p, dimension: d, time: 0)
            XCTAssertEqual(ratio, pow(a, 1 - 0.5 * Double(d)), accuracy: 1e-9)
            // The closed form agrees with the sign of ω² on either side of it.
            let kc = model.criticalWavenumber(p, dimension: d, time: t)
            XCTAssertTrue(model.dispersion(k: 0.99 * kc, p, dimension: d, time: t).isUnstable)
            XCTAssertFalse(model.dispersion(k: 1.01 * kc, p, dimension: d, time: t).isUnstable)
        }
    }

    func testQuinticCollapseTripsTheGuard() throws {
        let simulation = try Lab.seeded(model, preset: "bh_collapse", shape: .standard(dimension: 1, resolution: 1024))
        var collapsed = false
        for _ in 0..<400 where !collapsed { collapsed = simulation.advance(by: 0.02).collapsed }
        XCTAssertTrue(collapsed)
        // Once collapsed the simulation refuses to step.
        let time = simulation.time
        simulation.advance(by: 0.02)
        XCTAssertEqual(simulation.time, time)
    }
}

final class JeansGravityTests: XCTestCase {
    let model = JeansGravityModel()

    func testJeansClumpingConservesEnergy() throws {
        let simulation = try Lab.seeded(model, preset: "jeans_clump", shape: .standard(dimension: 1, resolution: 512))
        let start = simulation.snapshot
        var peak = start.maxAmplitude
        var drift = 0.0
        for _ in 0..<50 {
            let s = simulation.advance(by: 0.04)
            peak = max(peak, s.maxAmplitude)
            drift = max(drift, s.hamiltonianDrift / (abs(s.kineticEnergy) + abs(s.potentialEnergy) + 1))
        }
        XCTAssertGreaterThan(peak, 1.35 * start.maxAmplitude, "a mode below the Jeans wavenumber should clump")
        XCTAssertLessThan(drift, 1e-4)
    }

    /// The growth rate of a small mode matches the dispersion relation, which
    /// checks the Poisson solve and its sign in each rank.
    func testLinearGrowthRateMatchesDispersion() throws {
        for dimension in 1...3 {
            let shape = LatticeShape.standard(dimension: dimension, resolution: dimension == 1 ? 256 : 32)
            let simulation = try Lab.seeded(model, preset: "jeans_clump", shape: shape, ["kMode": 0.8])
            let p = simulation.parameters
            let dk = Double(shape.dk(axis: 0))
            let k = max(1, (p["kMode"] / dk).rounded()) * dk
            let gamma = model.dispersion(k: k, p, dimension: dimension, time: 0).growthRate
            XCTAssertGreaterThan(gamma, 0)

            // Contrast of |ψ| about the background grows as cosh(γt) from rest.
            func contrast(_ s: DiagnosticsSnapshot) -> Double { s.maxAmplitude / s.referenceAmplitude - 1 }
            let c0 = contrast(simulation.snapshot)
            let s = simulation.advance(by: 0.4)
            XCTAssertEqual(contrast(s) / c0, cosh(gamma * s.time), accuracy: 0.03 * cosh(gamma * s.time), "\(dimension)D")
        }
    }

    func testStableSoundDoesNotGrow() throws {
        let simulation = try Lab.seeded(model, preset: "acoustic_stable", shape: .standard(dimension: 1, resolution: 512))
        let start = simulation.snapshot.maxAmplitude
        var peak = start
        for _ in 0..<50 { peak = max(peak, simulation.advance(by: 0.04).maxAmplitude) }
        XCTAssertLessThan(peak, 1.02 * start)
    }

    func testExpansionSlowsCollapse() throws {
        func peak(hubble: Double) throws -> Double {
            let simulation = try Lab.seeded(model, preset: "jeans_clump", shape: .standard(dimension: 1, resolution: 512), ["hubble": hubble])
            let s = simulation.advance(by: 1.6)
            XCTAssertLessThan(s.relativeMassDrift, 2e-5)
            return s.peakRatio
        }
        XCTAssertLessThan(try peak(hubble: 0.8), try peak(hubble: 0) - 0.05)
    }
}

final class ModelSweepTests: XCTestCase {
    /// Every preset of every model runs in every dimension it supports and
    /// keeps its comoving mass.
    func testEveryPresetRunsInEveryDimension() throws {
        for model in ModelRegistry.standard.models {
            for dimension in model.supportedDimensions {
                let shape = LatticeShape.standard(dimension: dimension, resolution: [256, 64, 32, 16][dimension - 1])
                for preset in model.presets {
                    var p = Lab.parameters(model, preset.values)
                    p = model.adjusted(p, dimension: dimension)
                    let simulation = try Simulation(context: Lab.context, model: model, shape: shape)
                    let start = try simulation.configure(model: model, parameters: p, shape: shape, seed: preset.seed)
                    XCTAssertTrue(start.hamiltonian.isFinite && start.mass > 0, "\(model.id)/\(preset.id) \(dimension)D")
                    let s = simulation.advance(by: 0.02)
                    XCTAssertFalse(s.collapsed, "\(model.id)/\(preset.id) \(dimension)D")
                    XCTAssertLessThan(s.relativeMassDrift, 2e-5, "\(model.id)/\(preset.id) \(dimension)D")
                    if model.isConservative(p) {
                        XCTAssertLessThan(s.relativeHamiltonianDrift, 1e-4, "\(model.id)/\(preset.id) \(dimension)D")
                    }
                }
            }
        }
    }

    func testRunnerDeliversFramesInOrderWithoutBlocking() throws {
        let model = CubicNLSModel()
        let preset = model.preset(id: "akhmediev")!
        let advanced = expectation(description: "frames")
        advanced.expectedFulfillmentCount = 5
        advanced.assertForOverFulfill = false
        let times = Times()
        let configuration = SimulationRunner.Configuration(model: model, parameters: Lab.parameters(model, preset.values),
                                                           shape: .standard(dimension: 2, resolution: 128), seed: preset.seed)
        let runner = try SimulationRunner(context: Lab.context, initial: configuration) { frame in
            if frame.advanced {
                times.append(frame.diagnostics.time)
                advanced.fulfill()
            }
        }
        // Ask for far more frames than can be in flight; extra ticks coalesce.
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now(), repeating: .milliseconds(2))
        timer.setEventHandler { runner.tick(duration: 0.008) }
        timer.resume()
        wait(for: [advanced], timeout: 20)
        timer.cancel()
        let seen = times.values
        XCTAssertEqual(seen, seen.sorted())
        XCTAssertEqual(Set(seen).count, seen.count, "every frame advances")
        // No frame covers more than was asked for; an untimed lattice starts with fewer steps.
        XCTAssertGreaterThan(seen[0], 0)
        XCTAssertLessThanOrEqual(seen[0], 0.008 + 1e-9)
    }
}

private final class Times: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Double] = []
    func append(_ value: Double) { lock.lock(); storage.append(value); lock.unlock() }
    var values: [Double] { lock.lock(); defer { lock.unlock() }; return storage }
}
