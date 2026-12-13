import XCTest
import simd
import SwiftMath
@testable import WaveLabCore

final class HOSTests: XCTestCase {
    private let method = HOSWavesMethod()
    private let g = LinearOceanMethod.gravity

    /// A lattice eight cells wide, for waves that vary along x only.
    private func strip(_ scenario: WaterScenario, points: Int, _ overrides: [String: Double] = [:]) throws -> (WaterSimulation, HOSWavesMethod.WaveTrain) {
        var p = ParameterValues(defaultsOf: method)
        p.apply(method.preset(id: scenario.id)!.values)
        p.apply(overrides)
        let patch = Float(p["patch"])
        let shape = LatticeShape(extents: [points, 8], lengths: [patch, patch * 8 / Float(points)])
        let simulation = try WaterSimulation(context: Lab.context, method: method)
        try simulation.configure(.init(method: method, parameters: p, shape: shape, scenario: scenario))
        return (simulation, HOSWavesMethod.waveTrain(scenario, p, patch: p["patch"])!)
    }

    /// Complex amplitude of the wave with `mode` crests across the box, from the first row of the surface.
    private func harmonic(_ simulation: WaterSimulation, mode: Int) -> SIMD2<Double> {
        let n = simulation.shape.extents[0]
        let surface = Tank.surface(simulation)
        var sum = SIMD2<Double>.zero
        for x in 0..<n {
            let angle = -2 * Double.pi * Double(mode * x) / Double(n)
            sum += Double(surface[x].x) * SIMD2(cos(angle), sin(angle))
        }
        return sum * (2 / Double(n))
    }

    func testStokesWaveKeepsItsShapeAndOutrunsASmallWave() throws {
        let (simulation, train) = try strip(.stokesWave, points: 256)
        XCTAssertEqual(train.steepness, 0.2, accuracy: 1e-12)
        let omega = (g * train.wavenumber).squareRoot()
        let period = 2 * Double.pi / omega
        let start = (1...3).map { simd_length(harmonic(simulation, mode: $0 * train.waves)) }
        XCTAssertEqual(start[0], train.amplitude, accuracy: 1e-5 * train.amplitude)

        // Follow the phase of the first harmonic through forty periods, an eighth of a period at a time.
        var last = harmonic(simulation, mode: train.waves)
        var phase = 0.0
        var first = start[0]...start[0], second = start[1]...start[1]
        for _ in 0..<(8 * 40) {
            simulation.advance(by: period / 8)
            let now = harmonic(simulation, mode: train.waves)
            var turn = atan2(now.y, now.x) - atan2(last.y, last.x)
            turn -= 2 * Double.pi * (turn / (2 * Double.pi)).rounded()
            phase += turn
            last = now
            let a1 = simd_length(now), a2 = simd_length(harmonic(simulation, mode: 2 * train.waves))
            first = min(first.lowerBound, a1)...max(first.upperBound, a1)
            second = min(second.lowerBound, a2)...max(second.upperBound, a2)
        }
        let end = simulation.snapshot
        XCTAssertFalse(end.failed)

        // The shape: the wave and its bound second harmonic keep their heights. A third-order start
        // is not exactly the steady wave of the equations, which is the 0.3% and the 8%.
        XCTAssertGreaterThan(first.lowerBound, 0.997 * start[0])
        XCTAssertLessThan(first.upperBound, 1.003 * start[0])
        XCTAssertGreaterThan(second.lowerBound, 0.92 * start[1])
        XCTAssertLessThan(second.upperBound, 1.15 * start[1])
        XCTAssertEqual(start[1], 0.5 * train.steepness * train.amplitude, accuracy: 0.02 * start[1], "second harmonic of a Stokes wave")

        // The speed: c = sqrt(g/k) (1 + (ka)²/2), the next term being of order (ka)⁴ = 0.0016.
        let speed = -phase / end.time / train.wavenumber
        let small = (g / train.wavenumber).squareRoot()
        XCTAssertEqual(speed / small - 1, 0.5 * train.steepness * train.steepness, accuracy: 0.0016)
        XCTAssertEqual(speed, HOSWavesMethod.stokesSpeed(wavenumber: train.wavenumber, steepness: train.steepness), accuracy: 0.0016 * small)
        XCTAssertLessThan(end.relativeDrift(series: 2), 1e-4)
    }

    func testEnergyHoldsThroughARogueWave() throws {
        // A wave train of steepness 0.1 with a 15% ripple gathers into one tall crest and relaxes again.
        let (simulation, train) = try strip(.benjaminFeir, points: 512)
        let start = simulation.snapshot
        let period = 2 * Double.pi / (g * train.wavenumber).squareRoot()
        var tallest = 0.0
        var worstDrift = 0.0
        for _ in 0..<(20 * 200) {
            let s = simulation.advance(by: period / 20)
            tallest = max(tallest, s.measurement.readouts[1].value)
            worstDrift = max(worstDrift, s.relativeDrift(series: 2))
        }
        XCTAssertFalse(simulation.snapshot.failed)
        XCTAssertGreaterThan(tallest, 2 * start.measurement.readouts[1].value, "the train focused")
        XCTAssertLessThan(worstDrift, 5e-5)
        // While the energy holds, its two halves do not: the focus moves energy between height and motion.
        XCTAssertEqual(start.measurement.values[0], start.measurement.values[1], accuracy: 0.02 * start.measurement.values[2])
    }

    /// The growth rate of a small sideband pair at k(1 ± κ) on a deep-water train of steepness ε.
    ///
    /// Theory. Write η = Re B e^{i(kx − ωt)}. To fourth order in steepness the envelope B obeys Dysthe's
    /// equation (K. B. Dysthe, Proc. R. Soc. Lond. A 369, 105–114, 1979), in units with k = ω = 1:
    ///
    ///     B_t + ½B_x + (i/8)B_xx − (1/16)B_xxx + (i/2)|B|²B + (3/2)|B|²B_x + ¼B²B*_x + iB φ̄_x = 0,
    ///
    /// with the mean flow φ̄ harmonic below z = 0 and φ̄_z = ½(|B|²)_x on it. Perturb the uniform train,
    /// B = ε(1 + u)e^{−iε²t/2}, u = u₊e^{i(κx − Ωt)} + u₋* e^{−i(κx − Ω*t)}; the mean flow of the pair is
    /// φ̄_x = −½ε²|κ|(u + u*). Linearising gives, with X = Ω − ½κ − (3/2)ε²κ − κ³/16, P = κ²/8,
    /// α = ½ε²(1 − κ) and β = ¼ε²κ,
    ///
    ///     (α − P − X)u₊ + (α + β)u₋ = 0,    (α − β)u₊ + (α − P + X)u₋ = 0,
    ///
    /// so X² = P² − 2αP + β², and the pair grows at
    ///
    ///     Im Ω = (ω/8) κ √(8ε²(1 − κ) − κ² − 4ε⁴).
    ///
    /// Without the fourth-order terms this is Benjamin and Feir's result, (ω/8)κ√(8ε² − κ²) (T. B. Benjamin
    /// and J. E. Feir, J. Fluid Mech. 27, 417–430, 1967), which is 18% higher here.
    func testSidebandGrowsAtTheBenjaminFeirRate() throws {
        let (simulation, train) = try strip(.benjaminFeir, points: 256, ["height": 1.4, "ripple": 1e-4])
        let kappa = Double(train.sideband) / Double(train.waves)
        let theory = HOSWavesMethod.sidebandGrowthRate(wavenumber: train.wavenumber, steepness: train.steepness, sideband: kappa)
        let omega = (g * train.wavenumber).squareRoot()
        XCTAssertEqual(theory, omega / 8 * kappa * (8 * 0.0196 * (1 - kappa) - kappa * kappa - 4 * 0.0196 * 0.0196).squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(train.steepness, 0.14, accuracy: 1e-12)
        XCTAssertEqual(kappa, 0.2, accuracy: 1e-12)

        // Six e-foldings, sampled sixty times; the rate is the slope of the log of the sideband's
        // height over the second half, once the decaying mode has gone.
        let period = 2 * Double.pi / omega
        let samples = 60
        let stepsPerSample = Int((6 / theory / Double(samples) / (period / 20)).rounded(.up))
        var times: [Double] = [], logs: [Double] = []
        for _ in 0..<samples {
            for _ in 0..<stepsPerSample { simulation.advance(by: period / 20) }
            times.append(simulation.time)
            logs.append(log(simd_length(harmonic(simulation, mode: train.waves + train.sideband))))
        }
        XCTAssertFalse(simulation.snapshot.failed)
        let half = samples / 2
        let meanTime = times[half...].reduce(0, +) / Double(half), meanLog = logs[half...].reduce(0, +) / Double(half)
        var covariance = 0.0, variance = 0.0
        for i in half..<samples {
            covariance += (times[i] - meanTime) * (logs[i] - meanLog)
            variance += (times[i] - meanTime) * (times[i] - meanTime)
        }
        let measured = covariance / variance
        XCTAssertEqual(measured, theory, accuracy: 0.02 * theory)
        XCTAssertGreaterThan(logs[samples - 1] - logs[half], 2.5, "the sideband grew through the fit")
        XCTAssertLessThan(exp(logs[samples - 1]), 0.1 * train.amplitude, "and stayed small against the wave")
    }

    func testSmallWavesMatchTheLinearOcean() throws {
        // The first correction to a small wave is its bound second harmonic, smaller than the wave
        // by its steepness: at a ten-thousandth of the scenario's height, about 1e-5.
        let height = 1e-4
        // The last case is in 4 m of water, where the bed slows the long waves.
        for (scenario, depth) in [(WaterScenario.drop, 200.0), (.waveGroup, 200), (.drop, 4)] {
            let (nonlinear, _) = try Tank.simulation(method, scenario: scenario, resolution: 256, ["height": height, "depth": depth])
            let (linear, _) = try Tank.simulation(LinearOceanMethod(), scenario: scenario, resolution: 256, ["depth": depth])
            for seconds in [0.0, 20.0] {
                // Whatever steps the nonlinear run takes, the linear part of each is exact.
                nonlinear.advance(by: seconds)
                linear.advance(by: seconds)
                let ocean = Tank.surface(linear).map(\.x)
                let largest = ocean.map(abs).max()!
                let difference = zip(Tank.surface(nonlinear), ocean).map { abs($0.x / Float(height) - $1) }.max()!
                XCTAssertLessThan(difference, 5e-5 * largest, "\(scenario.id) in \(depth) m after \(seconds) s")
            }
            XCTAssertGreaterThan(nonlinear.stepCount, 10)
            XCTAssertLessThan(nonlinear.stepCount, 200, "in steps far longer than a display frame")
            // Energies scale with the square of the height.
            let scale = height * height, energy = linear.snapshot.measurement.values
            XCTAssertEqual(nonlinear.snapshot.measurement.values[2] / scale, energy[2], accuracy: 1e-4 * energy[2])
            XCTAssertEqual(nonlinear.snapshot.measurement.values[1] / scale, energy[1], accuracy: 1e-4 * energy[2])
        }
    }

    func testEnergyHoldsOverAShallowBed() throws {
        // A bump half a metre high spreading over 4 m of water: the depth enters through tanh(kh) alone.
        let (simulation, _) = try Tank.simulation(method, scenario: .drop, resolution: 256, ["height": 0.5, "depth": 4])
        let start = simulation.snapshot.measurement.values
        XCTAssertEqual(start[0], 0, accuracy: 1e-3 * start[2], "released from rest")
        var worstDrift = 0.0
        for _ in 0..<400 { worstDrift = max(worstDrift, simulation.advance(by: 0.05).relativeDrift(series: 2)) }
        XCTAssertFalse(simulation.snapshot.failed)
        XCTAssertLessThan(worstDrift, 1e-5)
        let end = simulation.snapshot.measurement.values
        XCTAssertEqual(end[0], end[1], accuracy: 0.05 * end[2], "spreading rings: half height, half motion")
    }

    func testTimeRunsBackwards() throws {
        // A group of steepness 0.14: steep enough that its envelope changes shape as it travels.
        let (simulation, _) = try Tank.simulation(method, scenario: .waveGroup, resolution: 512)
        let before = Tank.surface(simulation)
        let height = before.map { abs($0.x) }.max()!
        for _ in 0..<200 { simulation.advance(by: 0.1) }
        XCTAssertGreaterThan(zip(before, Tank.surface(simulation)).map { abs($0.x - $1.x) }.max()!, 0.5 * height, "the group has moved")
        for _ in 0..<200 { simulation.advance(by: -0.1) }
        XCTAssertEqual(simulation.time, 0, accuracy: 1e-9)
        XCTAssertLessThan(zip(before, Tank.surface(simulation)).map { abs($0.x - $1.x) }.max()!, 1e-4 * height)
    }

    func testAWaveThatBreaksStopsTheRun() throws {
        // Two and a half times the height of the wind sea is far past what any sea can hold.
        let (simulation, _) = try Tank.simulation(method, scenario: .randomSea, resolution: 256, ["height": 2.5])
        var snapshot = simulation.snapshot
        for _ in 0..<600 where !snapshot.failed { snapshot = simulation.advance(by: 0.1) }
        XCTAssertEqual(snapshot.measurement.failure, "The wave is breaking, which this method cannot follow.")
        XCTAssertLessThan(snapshot.time, 60)
        let stopped = simulation.time
        simulation.advance(by: 1)
        XCTAssertEqual(simulation.time, stopped, "a failed run does not advance")
    }

    func testTheSeaStartsAsTheOceanDoes() throws {
        // Same scenario, seed and parameters: the same surface, less the waves shorter than the method keeps.
        let (nonlinear, p) = try Tank.simulation(method, scenario: .randomSea, resolution: 256)
        let (linear, _) = try Tank.simulation(LinearOceanMethod(), scenario: .randomSea, resolution: 256)
        let ocean = Tank.surface(linear).map(\.x)
        let rms = (ocean.map { Double($0 * $0) }.reduce(0, +) / Double(ocean.count)).squareRoot()
        let difference = (zip(Tank.surface(nonlinear), ocean).map { Double(($0.x - $1) * ($0.x - $1)) }.reduce(0, +) / Double(ocean.count)).squareRoot()
        XCTAssertLessThan(difference, 0.08 * rms)
        XCTAssertEqual(nonlinear.snapshot.measurement.spectrumMaxK, linear.snapshot.measurement.spectrumMaxK)
        // The peak of the spectrum is the ocean's, shell for shell.
        let mine = nonlinear.snapshot.measurement.spectrum, theirs = linear.snapshot.measurement.spectrum
        for bin in 0..<12 { XCTAssertEqual(mine[bin], theirs[bin], accuracy: 1e-4 * theirs.max()!, "shell \(bin)") }
        XCTAssertEqual(method.spectrumTarget(k: 0.1, binWidth: 0.01, p, scenario: .randomSea), LinearOceanMethod().spectrumTarget(k: 0.1, binWidth: 0.01, p, scenario: .randomSea))
    }

    func testEveryFormulaTypesets() {
        func assertTypesets(_ latex: String, _ context: String) {
            var error: NSError?
            XCTAssertNotNil(MTMathListBuilder.build(fromString: latex, error: &error), "\(context): \(latex)")
            XCTAssertNil(error, "\(context): \(latex)")
        }
        func mathSegments(_ prose: String) -> [String] {
            let parts = prose.components(separatedBy: "$")
            XCTAssertEqual(parts.count % 2, 1, "unbalanced $ in: \(prose)")
            return stride(from: 1, to: parts.count, by: 2).map { parts[$0] }
        }
        for token in method.tokens {
            assertTypesets(token.latex, token.id)
            for segment in mathSegments(token.explanation) + mathSegments(token.analogy) { assertTypesets(segment, "\(token.id) prose") }
        }
        XCTAssertEqual(Set(method.tokens.map(\.id)).count, method.tokens.count)
        for parameter in method.parameters { assertTypesets(parameter.latex, parameter.id) }
        for series in method.series { assertTypesets(series.latex, series.id) }
        for scenario in method.scenarios {
            var p = ParameterValues(defaultsOf: method)
            p.apply(method.preset(id: scenario.id)!.values)
            for segment in mathSegments(method.note(p, scenario: scenario) ?? "") { assertTypesets(segment, "\(scenario.id) note") }
        }
        XCTAssertEqual(method.scenarios.map(\.id), ["random_sea", "swell", "drop", "wave_group", "stokes_wave", "benjamin_feir"])
    }
}
