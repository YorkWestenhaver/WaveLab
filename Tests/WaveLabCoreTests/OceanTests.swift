import XCTest
import simd
@testable import WaveLabCore

/// Helpers for tests that drive a `WaterSimulation` directly on the GPU.
enum Tank {
    static func simulation(_ method: any WaterMethod, scenario: WaterScenario, resolution: Int? = nil,
                           _ overrides: [String: Double] = [:]) throws -> (WaterSimulation, ParameterValues) {
        var p = ParameterValues(defaultsOf: method)
        p.apply(method.preset(id: scenario.id)!.values)
        p.apply(overrides)
        let dimension = method.supportedDimensions[0]
        let shape = method.lattice(dimension: dimension, resolution: resolution ?? method.defaultResolution(dimension: dimension), p)
        let simulation = try WaterSimulation(context: Lab.context, method: method)
        try simulation.configure(.init(method: method, parameters: p, shape: shape, scenario: scenario))
        return (simulation, p)
    }

    /// The surface picture's sites as (height, shift x, shift y, foam).
    static func surface(_ simulation: WaterSimulation) -> [SIMD4<Float>] {
        let state = simulation.renderState
        let pointer = state.picture.buffers[0].contents().bindMemory(to: SIMD4<Float>.self, capacity: state.shape.totalCount)
        return Array(UnsafeBufferPointer(start: pointer, count: state.shape.totalCount))
    }
}

final class OceanTests: XCTestCase {
    private let method = LinearOceanMethod()

    func testEnergyIsConstantAndWindSeaMatchesItsSpectrum() throws {
        // A large patch, so that many modes sit near the peak and the random draw averages out.
        let (simulation, p) = try Tank.simulation(method, scenario: .randomSea, resolution: 512, ["patch": 1024])
        let start = simulation.snapshot
        // The variance of the height is the integral of the spectrum the sea was drawn from.
        let shape = simulation.shape
        let dk = Double(shape.dk(axis: 0))
        var expected = 0.0
        for iy in 0..<shape.extents[1] {
            for ix in 0..<shape.extents[0] {
                let kx = Double(shape.wavenumber(axis: 0, index: ix)), ky = Double(shape.wavenumber(axis: 1, index: iy))
                let k = (kx * kx + ky * ky).squareRoot()
                guard k > 0 else { continue }
                let angle = atan2(ky, kx) - p["direction"] * Double.pi / 180
                let spreading = LinearOceanMethod.spreadingNorm(p["spread"]) * pow(abs(cos(0.5 * angle)), 2 * p["spread"])
                expected += LinearOceanMethod.wavenumberSpectrum(k: k, wind: p["wind"], gamma: p["gamma"]) * spreading / k * dk * dk
            }
        }
        let total = start.measurement.values[2]
        XCTAssertEqual(total / LinearOceanMethod.gravity, expected, accuracy: 0.08 * expected, "mean square height against the spectrum")
        // Travelling waves with random phases hold half their energy as height.
        XCTAssertEqual(start.measurement.values[1], 0.5 * total, accuracy: 0.05 * total)

        var end = start
        for _ in 0..<400 { end = simulation.advance(by: 0.05) }
        XCTAssertEqual(end.time, 20, accuracy: 1e-9)
        XCTAssertLessThan(end.relativeDrift(series: 2), 2e-5)
    }

    func testDropStartsAtRestAndSharesItsEnergyOut() throws {
        let (simulation, _) = try Tank.simulation(method, scenario: .drop, resolution: 256)
        let start = simulation.snapshot.measurement.values
        XCTAssertEqual(start[1], start[2], accuracy: 1e-4 * start[2], "at rest all the energy is height")
        XCTAssertEqual(start[0], 0, accuracy: 1e-4 * start[2])
        let later = simulation.advance(by: 6).measurement.values
        XCTAssertEqual(later[1], 0.5 * later[2], accuracy: 0.05 * later[2], "spreading rings: half height, half motion")
    }

    func testWaveGroupTravelsAtHalfThePhaseSpeed() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .waveGroup, resolution: 256)
        let shape = simulation.shape
        func centroid() -> Double {
            let surface = Tank.surface(simulation)
            var weight = 0.0, moment = 0.0
            for (flat, site) in surface.enumerated() {
                let energy = Double(site.x * site.x)
                weight += energy
                moment += energy * Double(shape.coordinate(axis: 0, index: shape.axisIndex(flat: flat, axis: 0)))
            }
            return moment / weight
        }
        let before = centroid()
        let seconds = 20.0
        simulation.advance(by: seconds)
        let k = LinearOceanMethod.groupWavenumber(patch: p["patch"])
        let groupSpeed = 0.5 * (LinearOceanMethod.gravity / k).squareRoot()
        XCTAssertEqual((centroid() - before) / seconds, groupSpeed, accuracy: 0.03 * groupSpeed)
    }

    func testTimeRunsBackwards() throws {
        let (simulation, _) = try Tank.simulation(method, scenario: .randomSea, resolution: 128)
        let before = Tank.surface(simulation)
        simulation.advance(by: 30)
        XCTAssertGreaterThan(zip(before, Tank.surface(simulation)).map { abs($0.x - $1.x) }.max()!, 0.1, "the sea has moved")
        simulation.advance(by: -30)
        let height = Float(simulation.snapshot.measurement.readouts[0].value)
        XCTAssertLessThan(zip(before, Tank.surface(simulation)).map { abs($0.x - $1.x) }.max()!, 1e-3 * height)
    }

    func testShallowWaterCapsTheWaveSpeed() throws {
        // In 2 m of water nothing outruns sqrt(g h), so the rings of a drop stay inside that radius.
        let depth = 2.0
        let (simulation, _) = try Tank.simulation(method, scenario: .drop, resolution: 256, ["depth": depth])
        // Short enough that the rings have not reached the edge of the periodic box.
        let seconds = 6.0
        simulation.advance(by: seconds)
        let shape = simulation.shape
        let reach = (LinearOceanMethod.gravity * depth).squareRoot() * seconds + 4 * 0.03 * Double(shape.lengths[0])
        var inside = 0.0, outside = 0.0
        for (flat, site) in Tank.surface(simulation).enumerated() {
            let x = Double(shape.coordinate(axis: 0, index: shape.axisIndex(flat: flat, axis: 0)))
            let y = Double(shape.coordinate(axis: 1, index: shape.axisIndex(flat: flat, axis: 1)))
            if (x * x + y * y).squareRoot() < reach { inside += Double(site.x * site.x) } else { outside += Double(site.x * site.x) }
        }
        XCTAssertLessThan(outside, 1e-4 * inside)
    }

    func testADisturbanceLandsWhereItIsDropped() throws {
        let (simulation, _) = try Tank.simulation(method, scenario: .drop, resolution: 256)
        simulation.advance(by: 40)   // let the scenario's own bump spread out
        let before = simulation.snapshot.measurement.values[2]
        let target = SIMD2<Float>(30, -20)
        simulation.disturb(WaterDisturbance(position: target, radius: 3, strength: 1))
        XCTAssertGreaterThan(simulation.snapshot.measurement.values[2], 1.1 * before, "the drop adds energy")
        let shape = simulation.shape
        let surface = Tank.surface(simulation)
        let top = surface.indices.max { surface[$0].x < surface[$1].x }!
        let x = shape.coordinate(axis: 0, index: shape.axisIndex(flat: top, axis: 0))
        let y = shape.coordinate(axis: 1, index: shape.axisIndex(flat: top, axis: 1))
        XCTAssertLessThan(simd_distance(SIMD2(x, y), target), 2 * shape.dx(axis: 0))
    }

    func testEveryScenarioOfEveryMethodRuns() throws {
        for method in WaterRegistry.standard.methods {
            for scenario in method.scenarios {
                let (simulation, _) = try Tank.simulation(method, scenario: scenario, resolution: method.resolutions(dimension: method.supportedDimensions[0])[0])
                let snapshot = simulation.advance(by: 5 * method.frameTime(ParameterValues(defaultsOf: method)))
                XCTAssertFalse(snapshot.failed, "\(method.id) \(scenario.id)")
                XCTAssertEqual(snapshot.measurement.values.count, method.series.count, "\(method.id) \(scenario.id)")
                XCTAssertTrue(snapshot.measurement.values.allSatisfy(\.isFinite), "\(method.id) \(scenario.id)")
            }
        }
    }
}
