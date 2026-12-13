import XCTest
import SwiftMath
import simd
@testable import WaveLabCore

final class ParticleTests: XCTestCase {
    private let method = ParticleFluidMethod()
    private let gravity = 9.8

    private func parameters(_ scenario: WaterScenario, _ overrides: [String: Double] = [:]) -> ParameterValues {
        var p = ParameterValues(defaultsOf: method)
        p.apply(method.preset(id: scenario.id)!.values)
        p.apply(overrides)
        return p
    }

    /// A simulation at the method's smallest particle count.
    private func simulation(_ scenario: WaterScenario, _ overrides: [String: Double] = [:]) throws -> (WaterSimulation, ParticleTank) {
        let p = parameters(scenario, overrides)
        let shape = method.lattice(dimension: 2, resolution: method.resolutions(dimension: 2)[0], p)
        let simulation = try WaterSimulation(context: Lab.context, method: method)
        try simulation.configure(.init(method: method, parameters: p, shape: shape, scenario: scenario))
        return (simulation, ParticleTank(shape: shape))
    }

    private func vectors(_ picture: WaterPicture, buffer: Int) -> [SIMD3<Float>] {
        let pointer = picture.buffers[buffer].contents().bindMemory(to: SIMD4<Float>.self, capacity: picture.count)
        return (0..<picture.count).map { SIMD3(pointer[$0].x, pointer[$0].y, pointer[$0].z) }
    }

    private func densities(_ picture: WaterPicture) -> [Float] {
        Array(UnsafeBufferPointer(start: picture.buffers[2].contents().bindMemory(to: Float.self, capacity: picture.count), count: picture.count))
    }

    // MARK: - The cell index

    func testTheCellIndexFindsExactlyTheNeighboursABruteForceSearchFinds() throws {
        // About a thousand particles, so that the brute-force search over all pairs is cheap.
        let shapes = [LatticeShape(extents: [128, 64], lengths: [12, 6]), LatticeShape(extents: [32, 16, 16], lengths: [12, 6, 6])]
        for shape in shapes {
            let solver = try ParticleFluidSolver(context: Lab.context)
            try solver.configure(parameters: parameters(.damBreak), shape: shape, scenario: .damBreak)
            let tank = ParticleTank(shape: shape)
            // Let the column fall until the particles are well off their lattice, then sort them where they stand.
            let commands = Lab.context.queue.makeCommandBuffer()!
            solver.encodeSteps(Int(0.5 / solver.stableStep), dt: solver.stableStep, commands: commands)
            solver.encodeSortInPlace(commands: commands)
            solver.encodeMeasurement(commands: commands)
            commands.commit()
            commands.waitUntilCompleted()

            let picture = solver.picture
            let n = picture.count
            let position = vectors(picture, buffer: 0)
            let grid = solver.index.uniforms
            let dims = SIMD3(Int(grid.dims.x), Int(grid.dims.y), Int(grid.dims.z))
            let cellCount = Int(grid.dims.w)
            let starts = UnsafeBufferPointer(start: solver.index.starts.contents().bindMemory(to: UInt32.self, capacity: cellCount + 1), count: cellCount + 1)
            let counts = UnsafeBufferPointer(start: solver.index.counts.contents().bindMemory(to: UInt32.self, capacity: cellCount), count: cellCount)

            XCTAssertEqual(Int(starts[cellCount]), n, "every particle is in a cell")
            XCTAssertTrue(zip(starts, starts.dropFirst()).allSatisfy { $0 <= $1 }, "the runs follow one another")
            XCTAssertTrue(counts.allSatisfy { $0 == 0 }, "the counts were all claimed")

            // The walk of CELL_FOR_NEIGHBOURS, on the CPU.
            let origin = SIMD3(grid.origin.x, grid.origin.y, grid.origin.z)
            let h2 = tank.smoothing * tank.smoothing
            var pairs = 0
            for i in 0..<n {
                let scaled = (position[i] - origin) * grid.origin.w
                let cell = SIMD3(min(max(Int(scaled.x.rounded(.down)), 0), dims.x - 1), min(max(Int(scaled.y.rounded(.down)), 0), dims.y - 1),
                                 min(max(Int(scaled.z.rounded(.down)), 0), dims.z - 1))
                var found = Set<Int>()
                for dz in dims.z > 1 ? -1...1 : 0...0 {
                    for dy in -1...1 {
                        let y = cell.y + dy, z = cell.z + dz
                        guard y >= 0, y < dims.y, z >= 0, z < dims.z else { continue }
                        let row = (z * dims.y + y) * dims.x
                        for j in Int(starts[row + max(cell.x - 1, 0)])..<Int(starts[row + min(cell.x + 1, dims.x - 1) + 1])
                        where simd_distance_squared(position[i], position[j]) < h2 {
                            found.insert(j)
                        }
                    }
                }
                let brute = Set((0..<n).filter { simd_distance_squared(position[i], position[$0]) < h2 })
                XCTAssertEqual(found, brute, "neighbours of particle \(i) in \(shape.rank)D")
                pairs += brute.count
            }
            XCTAssertGreaterThan(pairs, 8 * n, "the particles do have neighbours")

            // The kernels' own walk: the density they measured against the same sum over all pairs.
            let poly = Float(1 / tank.lattice.restSums(radius: tank.smoothing).poly)
            let measured = densities(picture)
            for i in 0..<n where all(position[i] - tank.lo .> tank.smoothing) && (0..<shape.rank).allSatisfy({ tank.hi[$0] - position[i][$0] > tank.smoothing }) {
                var sum: Float = 0
                for j in 0..<n {
                    let t = 1 - simd_distance_squared(position[i], position[j]) / h2
                    if t > 0 { sum += poly * t * t * t }
                }
                XCTAssertEqual(measured[i], sum, accuracy: 1e-4, "density of particle \(i) in \(shape.rank)D")
            }
        }
    }

    // MARK: - Physics

    func testWaterAtRestStaysAtRest() throws {
        // A flat pool with the pump off.
        let (simulation, tank) = try simulation(.fountain, ["pump": 0])
        let start = simulation.snapshot.measurement.values
        var end = simulation.snapshot
        for _ in 0..<240 { end = simulation.advance(by: 1.0 / 60) }
        let picture = simulation.renderState.picture

        // Density well inside the water: more than a smoothing radius and a half under the surface.
        let position = vectors(picture, buffer: 0)
        let density = densities(picture)
        let inside = (0..<picture.count).filter { position[$0].y - tank.lo.y < tank.restLevel - 1.5 * tank.smoothing }
        let mean = inside.reduce(0.0) { $0 + Double(density[$1]) } / Double(inside.count)
        // The pool settles under its own weight until it pushes back; see `stableStep`.
        XCTAssertEqual(mean, 1, accuracy: 0.02, "mean density over rest density")
        XCTAssertLessThan(density.max()!, 1.05, "no particle is squeezed hard")

        // Speeds against that of a long wave on the pool, sqrt(g h).
        let wave = (gravity * Double(tank.restLevel)).squareRoot()
        let speeds = vectors(picture, buffer: 1).map { Double(simd_length($0)) }.sorted()
        let rms = (speeds.reduce(0.0) { $0 + $1 * $1 } / Double(speeds.count)).squareRoot()
        let almostAll = speeds[speeds.count - 1 - speeds.count / 1000]
        print(String(format: "REST: mean density %.4f, largest %.4f, rms speed %.4f m/s, all but one in a thousand under %.4f m/s, fastest %.3f m/s, sqrt(g h) %.2f m/s, potential %.4f -> %.4f",
                     mean, density.max()!, rms, almostAll, speeds.last!, wave, start[1], end.measurement.values[1]))
        // Measured: rms 0.002 m/s, all but one in a thousand under 0.025 m/s, the fastest 0.05 m/s.
        XCTAssertLessThan(rms, 0.005 * wave, "rms speed")
        XCTAssertLessThan(almostAll, 0.02 * wave, "all but one particle in a thousand")
        XCTAssertLessThan(speeds.last!, 0.05 * wave, "fastest particle")
        XCTAssertEqual(end.measurement.values[1], start[1], accuracy: 0.01 * start[1], "the pool is as deep as it was")
        XCTAssertLessThan(end.measurement.values[3], 1, "mean density error, per cent")
    }

    func testABlobInFreeFallGainsTheSpeedGravityGivesIt() throws {
        let (simulation, tank) = try simulation(.drop)
        let picture = simulation.renderState.picture
        let blob = vectors(picture, buffer: 0).filter { $0.y - tank.lo.y > tank.poolDepth + 0.5 * tank.blobFall }.count
        XCTAssertGreaterThan(blob, picture.count / 20)
        // Before the blob lands, the only kinetic energy is its own: (g t)² / 2 for its share of the particles.
        let seconds = 0.5 * (2 * Double(tank.blobFall) / gravity).squareRoot()
        let kinetic = simulation.advance(by: seconds).measurement.values[0]
        let expected = Double(blob) / Double(picture.count) * 0.5 * pow(gravity * seconds, 2)
        XCTAssertEqual(kinetic, expected, accuracy: 0.02 * expected)
    }

    func testTheDamBreakFrontStaysUnderTheSpeedTheoryAllows() throws {
        // The reference is Ritter's (1892) solution of the shallow-water equations for a dam
        // break on a dry floor: the front runs at 2 sqrt(g h0), and nothing in an inviscid
        // collapse from rest outruns it. That is a bound, not a prediction: a column as tall
        // as this one starts slower, and experiments stay below it. Martin and Moyce (1952)
        // measured the front of exactly this column (n² = 2). Their table is not used here
        // because I could not check its numbers against the paper, so the front is only
        // printed in their units, Z = x / a against T = t sqrt(2 g / a), for comparison by hand.
        let (simulation, tank) = try simulation(.damBreak)
        let width = Double(tank.damWidth)
        let ritter = 2 * (gravity * 2 * width).squareRoot()
        let binWidth = Double(tank.length) / Double(ParticleFluidSolver.profileBins)
        var fronts: [(time: Double, front: Double)] = []
        var line = "FRONT (T, Z):"
        while simulation.time < 1.25 {
            let snapshot = simulation.advance(by: 1.0 / 60)
            let surface = snapshot.measurement.profile!.curves[0].values
            // The front: the far edge of the last column of the profile with water standing in it.
            let front = Double((surface.lastIndex { $0 > 2 * tank.lattice.spacing } ?? 0) + 1) * binWidth
            fronts.append((snapshot.time, front))
            XCTAssertLessThanOrEqual(front, width + ritter * snapshot.time + binWidth + Double(tank.smoothing), "front at t = \(snapshot.time)")
            if fronts.count % 10 == 0 {
                line += String(format: " (%.2f, %.2f)", snapshot.time * (2 * gravity / width).squareRoot(), front / width)
            }
        }
        print(line)
        // Not from theory, a check that the water does run: once the column has collapsed
        // the front moves at more than half Ritter's speed.
        let early = fronts.first { $0.time >= 0.7 }!, late = fronts.first { $0.time >= 1.1 }!
        let speed = (late.front - early.front) / (late.time - early.time)
        print(String(format: "FRONT: %.2f m/s between t = 0.7 and 1.1 s, Ritter %.2f m/s", speed, ritter))
        XCTAssertGreaterThan(speed, 0.5 * ritter)
        XCTAssertLessThan(speed, ritter)
    }

    func testNothingLeavesTheTankAndEnergyDoesNotGrow() throws {
        for scenario in [WaterScenario.damBreak, .drop, .slosh, .doubleDam] {
            let (simulation, tank) = try simulation(scenario)
            let count = simulation.renderState.picture.count
            let start = simulation.snapshot.measurement.values[2]
            var lowest = start
            var highest = start
            var rebound = 0.0
            for frame in 1...480 {
                let snapshot = simulation.advance(by: 1.0 / 60)
                XCTAssertFalse(snapshot.failed)
                let energy = snapshot.measurement.values[2]
                highest = max(highest, energy)
                rebound = max(rebound, energy - lowest)
                lowest = min(lowest, energy)
                guard frame % 30 == 0 else { continue }
                let picture = simulation.renderState.picture
                XCTAssertEqual(picture.count, count)
                XCTAssertEqual(Int(snapshot.measurement.readouts[0].value), count)
                for point in vectors(picture, buffer: 0) {
                    XCTAssertTrue(point.x > tank.lo.x && point.x < tank.hi.x && point.y > tank.lo.y && point.y < tank.hi.y && point.z == 0,
                                  "\(point) is outside the tank")
                }
            }
            print(String(format: "ENERGY %@: start %.3f, highest %.3f, end %.3f, largest rise above an earlier low %.4f of the start",
                         scenario.id, start, highest, simulation.snapshot.measurement.values[2], rebound / start))
            // The lattice the water starts on relaxes a little in the first frames, which
            // can lift the energy by a part in a thousand.
            XCTAssertLessThan(highest, 1.005 * start, "\(scenario.id): energy never exceeds what it started with")
            // Water squeezed in an impact springs back, so the sum of kinetic and potential
            // energy can recover a little of what it had just lost: between 0.4% and 1.5% of
            // the start over thirty runs of the dam break, which differ in rounding.
            XCTAssertLessThan(rebound, 0.03 * start, "\(scenario.id): rebound")
            XCTAssertLessThan(simulation.snapshot.measurement.values[2], 0.95 * start, "\(scenario.id): the method dissipates")
        }
    }

    func testADragCarriesTheWaterAndATapBurstsIt() throws {
        let (simulation, tank) = try simulation(.fountain, ["pump": 0])
        simulation.advance(by: 0.5)
        let before = simulation.snapshot.measurement.values[0]
        // A drag to the right through the pool, in the middle of the tank.
        let point = SIMD2<Float>(0, tank.lo.y + 0.5 * tank.restLevel)
        simulation.disturb(WaterDisturbance(position: point, radius: 0.02 * tank.length, strength: 0.5, velocity: SIMD2(3, 0)))
        let picture = simulation.renderState.picture
        let momentum = vectors(picture, buffer: 1).reduce(SIMD3<Float>.zero, +) / Float(picture.count)
        XCTAssertGreaterThan(momentum.x, 0.01, "the water under the pointer moves with it")
        XCTAssertLessThan(abs(momentum.y), 0.5 * momentum.x)
        let dragged = simulation.snapshot.measurement.values[0]
        XCTAssertGreaterThan(dragged, before + 0.01)

        // A tap high above the water lands on the surface below it and throws water up.
        simulation.disturb(WaterDisturbance(position: SIMD2(-3, 0.4 * tank.height), radius: 0.02 * tank.length, strength: 1))
        XCTAssertGreaterThan(simulation.snapshot.measurement.values[0], dragged + 0.01)
        let lifted = vectors(simulation.renderState.picture, buffer: 1).reduce(SIMD3<Float>.zero, +) / Float(picture.count)
        XCTAssertGreaterThan(lifted.y, 0.01)
    }

    func testThePumpDrivesAJet() throws {
        let (simulation, tank) = try simulation(.fountain)
        let start = simulation.snapshot.measurement.values[2]
        simulation.advance(by: 1.5)
        XCTAssertGreaterThan(simulation.snapshot.measurement.values[2], 1.05 * start, "the pump adds energy")
        // The jet stands above the middle of the pool.
        let surface = simulation.snapshot.measurement.profile!.curves[0].values
        XCTAssertGreaterThan(surface[surface.count / 2], 2 * tank.restLevel)
    }

    // MARK: - What the interface is told

    func testEveryScenarioHoldsTheParticlesTheResolutionNames() throws {
        for resolution in method.resolutions(dimension: 2) {
            let shape = method.lattice(dimension: 2, resolution: resolution, ParameterValues(defaultsOf: method))
            XCTAssertEqual(shape.rank, 2)
            XCTAssertEqual(Double(shape.totalCount) * Double(ParticleTank.waterShare), Double(resolution), "one particle per site of the water's eighth")
        }
        for scenario in method.scenarios {
            let (simulation, _) = try simulation(scenario)
            let nominal = Double(method.resolutions(dimension: 2)[0])
            XCTAssertEqual(Double(simulation.renderState.picture.count), nominal, accuracy: 0.02 * nominal, scenario.id)
        }
    }

    func testEveryFormulaTypesets() throws {
        func assertTypesets(_ latex: String) {
            var error: NSError?
            XCTAssertNotNil(MTMathListBuilder.build(fromString: latex, error: &error), latex)
            XCTAssertNil(error, latex)
        }
        func segments(_ prose: String) -> [String] {
            let parts = prose.components(separatedBy: "$")
            XCTAssertEqual(parts.count % 2, 1, "unbalanced $ in: \(prose)")
            return stride(from: 1, to: parts.count, by: 2).map { parts[$0] }
        }
        for token in method.tokens {
            assertTypesets(token.latex)
            (segments(token.explanation) + segments(token.analogy)).forEach(assertTypesets)
        }
        method.parameters.forEach { assertTypesets($0.latex) }
        method.series.forEach { assertTypesets($0.latex) }
        for scenario in method.scenarios {
            segments(method.note(parameters(scenario), scenario: scenario) ?? "").forEach(assertTypesets)
        }
        // The dam break's profile is drawn against the rest level at the start and against Ritter's curve just after.
        let (simulation, _) = try simulation(.damBreak)
        for measurement in [simulation.snapshot.measurement, simulation.advance(by: 0.05).measurement] {
            measurement.readouts.forEach { assertTypesets($0.latex) }
            measurement.profile!.curves.forEach { assertTypesets($0.latex) }
        }
        XCTAssertEqual(simulation.snapshot.measurement.profile!.curves[1].latex, #"h_{\mathrm{Ritter}}"#)
    }
}
