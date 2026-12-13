import XCTest
import SwiftMath
import simd
@testable import WaveLabCore

final class ShallowWaterTests: XCTestCase {
    private let method = ShallowWaterMethod()
    private let g = ShallowWaterMethod.gravity

    /// The depth of every cell: the picture's surface level less its bed.
    private func depths(_ simulation: WaterSimulation) -> [Float] {
        let state = simulation.renderState
        let bed = state.picture.buffers[1].contents().bindMemory(to: Float.self, capacity: state.shape.totalCount)
        return Tank.surface(simulation).enumerated().map { $1.x - bed[$0] }
    }

    /// Depth along the row through the middle of the box, and each cell's x.
    private func centreline(_ simulation: WaterSimulation) -> (x: [Double], depth: [Double]) {
        let shape = simulation.shape
        let nx = shape.extents[0]
        let row = depths(simulation)[(shape.extents[1] / 2) * nx..<(shape.extents[1] / 2 + 1) * nx]
        let dx = Double(shape.dx(axis: 0))
        return ((0..<nx).map { (Double($0) + 0.5) * dx - 0.5 * Double(shape.lengths[0]) }, row.map(Double.init))
    }

    /// Where the depth along the centreline last exceeds `level`, by linear interpolation.
    private func crossing(_ line: (x: [Double], depth: [Double]), level: Double) -> Double {
        guard let i = line.depth.lastIndex(where: { $0 > level }), i + 1 < line.depth.count else { return .nan }
        let t = (line.depth[i] - level) / (line.depth[i] - line.depth[i + 1])
        return line.x[i] + t * (line.x[i + 1] - line.x[i])
    }

    func testDamBreakOnAWetBedMatchesStoker() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .damBreak, resolution: 256)
        let exact = DamBreak(left: p["depth"] + p["height"], right: p["depth"])
        let dx = Double(simulation.shape.dx(axis: 0))
        let halfway = 0.5 * (exact.middle + exact.right)

        simulation.advance(by: 1.5)
        let early = crossing(centreline(simulation), level: halfway)
        simulation.advance(by: 1.5)
        let t = simulation.time
        XCTAssertLessThan(t, exact.validity(upstream: 32, downstream: 32), "no wave has reached a wall")
        let line = centreline(simulation)
        let late = crossing(line, level: halfway)

        XCTAssertEqual(late, exact.front * t, accuracy: 1.5 * dx, "where the bore is")
        XCTAssertEqual((late - early) / 1.5, exact.front, accuracy: 0.01 * exact.front, "how fast the bore moves")

        // The plateau behind the bore, clear of the bore's and the rarefaction's smeared ends.
        let tail = (exact.flow - (g * exact.middle).squareRoot()) * t
        let plateau = zip(line.x, line.depth).filter { $0.0 > tail + 8 * dx && $0.0 < exact.front * t - 8 * dx }.map(\.1)
        XCTAssertGreaterThan(plateau.count, 20)
        XCTAssertEqual(plateau.reduce(0, +) / Double(plateau.count), exact.middle, accuracy: 2e-3 * exact.middle, "how high the bore stands")
        XCTAssertLessThan(plateau.map { abs($0 - exact.middle) }.max()!, 0.01 * exact.middle, "the plateau is level")

        // The whole profile, the rarefaction included.
        let errors = zip(line.x, line.depth).map { abs($0.1 - exact.depth(xi: $0.0 / t)) }
        XCTAssertLessThan(errors.reduce(0, +) / Double(errors.count), 4e-3 * exact.left, "mean error of the profile")
        let fan = zip(line.x, errors).filter { $0.0 > -(g * exact.left).squareRoot() * t + 8 * dx && $0.0 < tail - 8 * dx }.map(\.1)
        XCTAssertLessThan(fan.max()!, 5e-3 * exact.left, "inside the rarefaction")
    }

    func testDamBreakOnADryBedFollowsRitter() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .damBreak, resolution: 512, ["depth": 0])
        let exact = DamBreak(left: p["height"], right: 0)
        XCTAssertEqual(exact.front, 2 * (g * p["height"]).squareRoot(), accuracy: 1e-12)
        // The tip thins to nothing, so its position is that of a depth: the
        // exact film is h deep at x / t = 2 c0 - 3 sqrt(g h).
        func filmSpeed(_ h: Double) -> Double { exact.front - 3 * (g * h).squareRoot() }
        let thick = 1e-2 * exact.left, thin = 1e-3 * exact.left

        simulation.advance(by: 1)
        let early = crossing(centreline(simulation), level: thick)
        simulation.advance(by: 1)
        let t = simulation.time
        let line = centreline(simulation)

        // The parabola h = (2 c0 - x / t)^2 / 9 g behind the tip.
        let body = zip(line.x, line.depth).filter { $0.0 < 0.8 * exact.front * t }
        XCTAssertLessThan(body.map { abs($0.1 - exact.depth(xi: $0.0 / t)) }.max()!, 0.012 * exact.left)
        // The computed tip trails the exact one, by less where the film is thicker.
        let late = crossing(line, level: thick)
        XCTAssertEqual(late, filmSpeed(thick) * t, accuracy: 0.025 * filmSpeed(thick) * t)
        XCTAssertEqual(late - early, filmSpeed(thick), accuracy: 0.03 * filmSpeed(thick), "the tip's speed over one second")
        let tip = crossing(line, level: thin)
        XCTAssertEqual(tip, filmSpeed(thin) * t, accuracy: 0.06 * filmSpeed(thin) * t)
        XCTAssertLessThan(tip, exact.front * t, "and stays behind 2 sqrt(g h0) t")
        XCTAssertGreaterThanOrEqual(depths(simulation).min()!, 0)
    }

    func testALakeAtRestOverAnUnevenBedStaysAtRest() throws {
        // Nothing released: a drowned cone, an island that stands out of the water, and a coast.
        let lakes: [(WaterScenario, slope: Double, shore: Bool)] = [(.island, 0.06, false), (.island, 0.25, true), (.tsunami, 0.08, true)]
        for (scenario, slope, shore) in lakes {
            let (simulation, _) = try Tank.simulation(method, scenario: scenario, resolution: 128, ["height": 0, "slope": slope])
            let before = depths(simulation)
            XCTAssertGreaterThan(before.max()! - before.filter { $0 > 0 }.min()!, 0.8, "\(scenario.id): the bed is uneven")
            XCTAssertEqual(before.contains(0), shore, "\(scenario.id): dry ground")
            let end = simulation.advance(by: 10)
            XCTAssertGreaterThan(end.stepCount, 400)
            let after = depths(simulation)
            let surface = Tank.surface(simulation)
            XCTAssertLessThan(surface.indices.filter { after[$0] > 0 }.map { abs(surface[$0].x) }.max()!, 1e-6, "\(scenario.id): the surface is still level")
            XCTAssertLessThan(end.measurement.readouts[1].value, 1e-5, "\(scenario.id): nothing moves")
            XCTAssertEqual(after.filter { $0 == 0 }.count, before.filter { $0 == 0 }.count, "\(scenario.id): the shore has not moved")
        }
    }

    func testVolumeHoldsAndDepthStaysPositiveThroughFloodingAndBores() throws {
        for scenario in [WaterScenario.bore, .tsunami, .beach] {
            let (simulation, _) = try Tank.simulation(method, scenario: scenario, resolution: 128)
            var end = simulation.snapshot
            for _ in 0..<12 {
                end = simulation.advance(by: 1)
                XCTAssertGreaterThanOrEqual(depths(simulation).min()!, 0, scenario.id)
            }
            XCTAssertFalse(end.failed, scenario.id)
            XCTAssertLessThan(end.relativeDrift(series: 3), 2e-6, "\(scenario.id): volume")
            XCTAssertLessThan(end.measurement.values[2], end.initialValues[2], "\(scenario.id): bores and friction only take energy")
        }
    }

    func testACentredDropStaysSymmetric() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .drop, resolution: 128)
        simulation.advance(by: 12)   // long enough for the rings to come back from the walls
        let n = simulation.shape.extents[0]
        let surface = Tank.surface(simulation).map(\.x)
        XCTAssertGreaterThan(surface.map(abs).max()!, 0.02 * Float(p["height"]), "the water is still moving")
        var worst: Float = 0
        for y in 0..<n {
            for x in 0..<n {
                let here = surface[y * n + x]
                worst = max(worst, abs(here - surface[y * n + (n - 1 - x)]), abs(here - surface[(n - 1 - y) * n + x]), abs(here - surface[x * n + y]))
            }
        }
        XCTAssertEqual(worst, 0, "mirror images and the transpose agree to the last bit")
    }

    func testSmallWavesTravelAtTheShallowWaterSpeed() throws {
        let depth = 2.0
        let (simulation, _) = try Tank.simulation(method, scenario: .drop, resolution: 256, ["depth": depth, "height": 0.02])
        // The ring's crest along the centreline, right of the centre.
        func crest() -> Double {
            let line = centreline(simulation)
            return line.x[line.x.indices.filter { line.x[$0] > 2 }.max { line.depth[$0] < line.depth[$1] }!]
        }
        simulation.advance(by: 2.5)
        let early = crest()
        simulation.advance(by: 2.5)
        let speed = (g * depth).squareRoot()
        XCTAssertEqual((crest() - early) / 2.5, speed, accuracy: 0.03 * speed)
    }

    func testADisturbanceAddsAHumpWhereItIsDropped() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .drop, resolution: 256, ["height": 0.1])
        simulation.advance(by: 30)
        let before = simulation.snapshot.measurement.values[3]
        let target = SIMD2<Float>(12, -9)
        let radius: Float = 2
        simulation.disturb(WaterDisturbance(position: target, radius: radius, strength: 1))
        let shape = simulation.shape
        let rise = 0.1 * max(p["height"], p["depth"])
        // The volume is reported as the mean depth over the side of the box.
        let added = 2 * Double.pi * Double(radius * radius) * rise / shape.domainVolume / Double(shape.lengths[0])
        XCTAssertEqual(simulation.snapshot.measurement.values[3] - before, added, accuracy: 0.01 * added)
        let surface = Tank.surface(simulation)
        let top = surface.indices.max { surface[$0].x < surface[$1].x }!
        let x = (Float(top % shape.extents[0]) + 0.5) * shape.dx(axis: 0) - 0.5 * shape.lengths[0]
        let y = (Float(top / shape.extents[0]) + 0.5) * shape.dx(axis: 1) - 0.5 * shape.lengths[1]
        XCTAssertLessThan(simd_distance(SIMD2(x, y), target), 2 * shape.dx(axis: 0))
    }

    func testTheStepObeysTheCourantCondition() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .damBreak, resolution: 128, ["depth": 0])
        let dx = Double(simulation.shape.dx(axis: 0))
        // Before the dam goes, the step already allows for the tip it is about to release.
        let tip = 2 * (g * p["height"]).squareRoot()
        XCTAssertLessThanOrEqual(simulation.stableStep, ShallowWaterSolver.courant * dx / tip * 1.0001)
        for _ in 0..<20 {
            let end = simulation.advance(by: 0.1)
            XCTAssertLessThanOrEqual(simulation.stableStep, ShallowWaterSolver.courant * dx / end.measurement.readouts[1].value)
        }
    }

    func testEveryScenarioRunsAtTheEndsOfItsParameterRanges() throws {
        func end(_ id: String, upper: Bool) -> Double {
            let range = method.parameters.first { $0.id == id }!.range
            return upper ? range.upperBound : range.lowerBound
        }
        // A dry floor under the tallest release on the steepest, roughest bed, and the opposite corner.
        let corners = [(false, true, true, true), (true, false, false, false), (false, false, true, false), (true, true, true, true)]
        for scenario in method.scenarios {
            for (depth, height, slope, friction) in corners {
                let values = ["depth": end("depth", upper: depth), "height": end("height", upper: height),
                              "slope": end("slope", upper: slope), "friction": end("friction", upper: friction)]
                let (simulation, _) = try Tank.simulation(method, scenario: scenario, resolution: 128, values)
                let result = simulation.advance(by: 4)
                let label = "\(scenario.id) \(values)"
                XCTAssertFalse(result.failed, label)
                XCTAssertTrue(result.measurement.values.allSatisfy(\.isFinite), label)
                XCTAssertGreaterThanOrEqual(depths(simulation).min()!, 0, label)
                XCTAssertLessThan(result.relativeDrift(series: 3), 5e-6, label)
                XCTAssertLessThan(result.measurement.readouts[1].value, 3 * (g * (values["depth"]! + values["height"]!)).squareRoot(), label)
            }
        }
    }

    func testEverythingTheMethodShowsTypesets() {
        func assertTypesets(_ latex: String) {
            var error: NSError?
            XCTAssertNotNil(MTMathListBuilder.build(fromString: latex, error: &error), latex)
            XCTAssertNil(error, "\(latex): \(error?.localizedDescription ?? "")")
        }
        func mathSegments(_ prose: String) -> [String] {
            let parts = prose.components(separatedBy: "$")
            XCTAssertEqual(parts.count % 2, 1, "unbalanced $ in: \(prose)")
            return stride(from: 1, to: parts.count, by: 2).map { parts[$0] }
        }
        for token in method.tokens {
            ([token.latex] + mathSegments(token.explanation) + mathSegments(token.analogy)).forEach(assertTypesets)
        }
        (method.parameters.map(\.latex) + method.series.map(\.latex)).forEach(assertTypesets)
        XCTAssertEqual(Set(method.tokens.map(\.id)).count, method.tokens.count)
        for scenario in method.scenarios {
            let (simulation, p) = try! Tank.simulation(method, scenario: scenario, resolution: 128)
            method.note(p, scenario: scenario).map(mathSegments)?.forEach(assertTypesets)
            let measurement = simulation.snapshot.measurement
            (measurement.readouts.map(\.latex) + (measurement.profile?.curves.map(\.latex) ?? [])).forEach(assertTypesets)
        }
    }
}
