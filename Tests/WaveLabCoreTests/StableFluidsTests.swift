import XCTest
import SwiftMath
import simd
@testable import WaveLabCore

final class StableFluidsTests: XCTestCase {
    private let method = StableFluidsMethod()
    private let frame = 1.0 / 60

    /// The flow picture's cells as (ink, ink, vorticity, kind) and their centre velocities.
    private func picture(_ simulation: WaterSimulation) -> (cells: [SIMD4<Float>], flow: [SIMD2<Float>]) {
        let state = simulation.renderState
        let count = state.shape.totalCount
        return (Array(UnsafeBufferPointer(start: state.picture.buffers[0].contents().bindMemory(to: SIMD4<Float>.self, capacity: count), count: count)),
                Array(UnsafeBufferPointer(start: state.picture.buffers[1].contents().bindMemory(to: SIMD2<Float>.self, capacity: count), count: count)))
    }

    func testEveryTermTypesets() {
        func assertTypesets(_ latex: String) {
            var error: NSError?
            XCTAssertNotNil(MTMathListBuilder.build(fromString: latex, error: &error), latex)
            XCTAssertNil(error, latex)
        }
        for token in method.tokens {
            assertTypesets(token.latex)
            for prose in [token.explanation, token.analogy] {
                let parts = prose.components(separatedBy: "$")
                XCTAssertEqual(parts.count % 2, 1, "unbalanced $ in: \(prose)")
                for index in stride(from: 1, to: parts.count, by: 2) { assertTypesets(parts[index]) }
            }
        }
        for latex in method.parameters.map(\.latex) + method.series.map(\.latex) { assertTypesets(latex) }
        XCTAssertEqual(Set(method.tokens.map(\.id)).count, method.tokens.count)
    }

    func testTaylorGreenVortexDecaysAtTheAnalyticRate() throws {
        // u = U cos kx sin ky, v = -U sin kx cos ky is an exact solution whose
        // only change is viscous: each velocity falls as exp(-2 nu k^2 t), so
        // energy and enstrophy fall as exp(-4 nu k^2 t).
        let (simulation, p) = try Tank.simulation(method, scenario: .taylorGreen, resolution: 256)
        let start = simulation.snapshot.measurement.values
        XCTAssertEqual(start[0], 0.25 * p["speed"] * p["speed"], accuracy: 1e-3, "mean of (u² + v²) / 2 is U² / 4")
        let k = 2 * Double.pi / StableFluidsMethod.height
        let rate = 4 * StableFluidsMethod.viscosity(p, scenario: .taylorGreen) * k * k
        var end = simulation.snapshot
        while end.time < 8 - 1e-9 { end = simulation.advance(by: frame) }
        let expected = exp(-rate * end.time)
        XCTAssertLessThan(expected, 0.55, "long enough for the decay to matter")
        XCTAssertEqual(end.measurement.values[0] / start[0], expected, accuracy: 1e-3 * expected, "kinetic energy")
        XCTAssertEqual(end.measurement.values[1] / start[1], expected, accuracy: 1e-3 * expected, "enstrophy")
    }

    func testPeriodicProjectionLeavesOnlyRoundOff() throws {
        // The flux out of a cell is a sum of four face velocities, each held
        // to about 6e-8 of itself; the series is that flux over U.
        let (simulation, _) = try Tank.simulation(method, scenario: .turbulence, resolution: 256)
        XCTAssertLessThan(simulation.snapshot.measurement.values[2], 5e-6, "the starting flow")
        var worst = 0.0
        for _ in 0..<120 { worst = max(worst, simulation.advance(by: frame).measurement.values[2]) }
        XCTAssertLessThan(worst, 5e-6)
        XCTAssertGreaterThan(simulation.snapshot.measurement.values[0], 0.3, "the turbulence is still turning")
    }

    func testInkIsConservedInAPeriodicBox() throws {
        // Tracing back and interpolating is not written in conservation
        // form, so the total is held only as well as the scheme is accurate:
        // to second order with the forward correction. Measured: 0.3 % over
        // these four seconds, in which the eddies shred both bands. The
        // tolerance is 1 %. (Clamped to its neighbours, the ink gained 20 %.)
        let (simulation, _) = try Tank.simulation(method, scenario: .turbulence, resolution: 256)
        func total() -> SIMD2<Double> { picture(simulation).cells.reduce(SIMD2<Double>(0, 0)) { $0 + SIMD2(Double($1.x), Double($1.y)) } }
        let before = total()
        let cells = picture(simulation).cells
        simulation.advance(by: 4)
        let after = total()
        XCTAssertGreaterThan(zip(cells, picture(simulation).cells).map { abs($0.x - $1.x) }.max()!, 0.5, "the ink has moved")
        XCTAssertEqual(after.x, before.x, accuracy: 0.01 * before.x)
        XCTAssertEqual(after.y, before.y, accuracy: 0.01 * before.y)
    }

    func testNothingFlowsThroughTheWallsOrTheCylinder() throws {
        let (simulation, p) = try Tank.simulation(method, scenario: .cylinder, resolution: 256)
        let shape = simulation.shape
        let (nx, ny) = (shape.extents[0], shape.extents[1])
        var worst = 0.0
        while simulation.time < 6 {
            let snapshot = simulation.advance(by: frame)
            // The impulsive start is the hardest moment for a fixed number of cycles.
            if snapshot.time > 0.5 { worst = max(worst, snapshot.measurement.values[2]) }
        }
        print(String(format: "FLUID cylinder %d x %d: largest flux out of a cell over U after the start: %.1e, at the end %.1e",
                     nx, ny, worst, simulation.snapshot.measurement.values[2]))
        XCTAssertLessThan(worst, 1e-3, "the stated tolerance of the walled projection")

        let (cells, flow) = picture(simulation)
        var solid = 0
        for (cell, velocity) in zip(cells, flow) where cell.w == 2 {
            solid += 1
            XCTAssertEqual(simd_length(velocity), 0, "the water inside the cylinder is at rest")
        }
        XCTAssertGreaterThan(solid, 100, "the cylinder is there")
        // Wall rows move with the stream and carry no flow across themselves.
        for x in 1..<(nx - 1) {
            XCTAssertEqual(flow[x].y, 0, accuracy: 1e-6)
            XCTAssertEqual(flow[(ny - 1) * nx + x].y, 0, accuracy: 1e-6)
        }
        // What enters through the inlet crosses every section downstream:
        // none is lost into a wall or the cylinder. A centre velocity is the
        // mean of two faces, so a column's sum is the flux through it.
        let inflow = p["speed"] * Double(ny)
        for x in stride(from: 2, to: nx - 2, by: 7) {
            let through = (0..<ny).reduce(0.0) { $0 + Double(flow[$1 * nx + x].x) }
            XCTAssertEqual(through, inflow, accuracy: 2e-3 * inflow, "column \(x)")
        }
    }

    func testCylinderShedsVorticesNearTheTextbookStrouhalNumber() throws {
        // St = f D / U is about 0.2 for Reynolds numbers of 100 to 200 in an
        // unbounded stream, and somewhat more between walls: here the
        // cylinder blocks 15 % of the tunnel.
        let (simulation, p) = try Tank.simulation(method, scenario: .cylinder, resolution: 256)
        while simulation.time < 30 { simulation.advance(by: frame) }
        let strouhal = try XCTUnwrap(simulation.snapshot.measurement.readouts.first { $0.latex.contains("St") }?.value, "the wake swings")
        print(String(format: "FLUID cylinder at Re %.0f on %d x %d: Strouhal number %.3f", p["reynolds"], simulation.shape.extents[0], simulation.shape.extents[1], strouhal))
        XCTAssertEqual(strouhal, 0.2, accuracy: 0.04)
        XCTAssertNotNil(simulation.snapshot.measurement.profile)
        XCTAssertTrue(simulation.snapshot.measurement.spectrum.isEmpty)
    }

    func testAStirPushesTheWaterAndLeavesInkWhereItLands() throws {
        // Viscous enough that the vortices have all but stopped.
        let (simulation, _) = try Tank.simulation(method, scenario: .taylorGreen, resolution: 128, ["reynolds": 20])
        simulation.advance(by: 6)
        let before = simulation.snapshot.measurement.values[0]
        let ink = picture(simulation).cells
        let target = SIMD2<Float>(0.4, -0.3)
        // A drag to the right at 2 m/s.
        let after = simulation.disturb(WaterDisturbance(position: target, radius: 0.04, strength: 0.5, velocity: SIMD2(2, 0)))
        XCTAssertGreaterThan(after.measurement.values[0], before + 3e-4, "the push adds energy")
        XCTAssertLessThan(after.measurement.values[2], 5e-6, "and the flow is projected again at once")

        let shape = simulation.shape
        let (cells, flow) = picture(simulation)
        let most = cells.indices.max { simd_reduce_add(cells[$0].lowHalf - ink[$0].lowHalf) < simd_reduce_add(cells[$1].lowHalf - ink[$1].lowHalf) }!
        let fastest = flow.indices.max { flow[$0].x < flow[$1].x }!
        for site in [most, fastest] {
            // Cell centres sit half a cell beyond the lattice coordinate.
            let centre = SIMD2(shape.coordinate(axis: 0, index: shape.axisIndex(flat: site, axis: 0)), shape.coordinate(axis: 1, index: shape.axisIndex(flat: site, axis: 1)))
                + 0.5 * shape.dx(axis: 0)
            XCTAssertLessThan(simd_distance(centre, target), 2 * shape.dx(axis: 0))
        }
        XCTAssertGreaterThan(flow[fastest].x, 0.3, "the water under the pointer moves the way it was dragged")
    }
}
