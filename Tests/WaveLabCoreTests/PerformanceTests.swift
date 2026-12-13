import XCTest
@testable import WaveLabCore

/// Prints the cost of one step on each lattice size. Run with
/// `swift test -c release --filter PerformanceTests`.
final class PerformanceTests: XCTestCase {
    private func millisecondsPerStep(_ model: any WaveModel, preset: String, dimension: Int, resolution: Int, steps: Int) throws -> Double {
        // A fresh field for every repetition, so none of them times a collapsed run.
        var best = Double.infinity
        for _ in 0..<3 {
            let simulation = try Lab.seeded(model, preset: preset, shape: .standard(dimension: dimension, resolution: resolution))
            let dt = min(simulation.stableTimeStep(), 0.002)
            simulation.advance(steps: 2, dt: dt)   // warm up
            let start = CFAbsoluteTimeGetCurrent()
            let snapshot = simulation.advance(steps: steps, dt: dt)
            XCTAssertFalse(snapshot.collapsed)
            XCTAssertEqual(snapshot.stepCount, steps + 2)
            best = min(best, (CFAbsoluteTimeGetCurrent() - start) * 1000 / Double(steps))
        }
        return best
    }

    /// The cost of one display frame of each water method, at its default
    /// and its finest grid, in its first scenario.
    func testWaterFrameCost() throws {
        for method in WaterRegistry.standard.methods {
            let dimension = method.supportedDimensions[0]
            let scenario = method.scenarios[0]
            for resolution in Set([method.defaultResolution(dimension: dimension), method.resolutions(dimension: dimension).last!]).sorted() {
                let (simulation, p) = try Tank.simulation(method, scenario: scenario, resolution: resolution)
                let frame = method.frameTime(p)
                simulation.advance(by: 2 * frame)   // warm up
                let frames = 40
                let stepsBefore = simulation.stepCount
                var gpu = 0.0
                let start = CFAbsoluteTimeGetCurrent()
                for _ in 0..<frames { gpu += simulation.advance(by: frame).gpuMilliseconds }
                let wall = (CFAbsoluteTimeGetCurrent() - start) * 1000 / Double(frames)
                XCTAssertFalse(simulation.snapshot.failed)
                print(String(format: "WATER %@ %@ %5d  frame %7.3f ms on the GPU, %7.3f ms in all, %d steps a frame",
                             method.id, scenario.id, resolution, gpu / Double(frames), wall, (simulation.stepCount - stepsBefore) / frames))
            }
        }
    }

    func testStepCostByLattice() throws {
        let cases: [(Int, Int, Int)] = [(1, 512, 200), (1, 2048, 200), (2, 256, 100), (2, 1024, 20), (3, 64, 40), (3, 128, 10), (3, 256, 4), (4, 16, 40), (4, 32, 10)]
        for (dimension, resolution, steps) in cases {
            let cubic = try millisecondsPerStep(CubicNLSModel(), preset: "akhmediev", dimension: dimension, resolution: resolution, steps: steps)
            let jeans = try millisecondsPerStep(JeansGravityModel(), preset: "jeans_clump", dimension: dimension, resolution: resolution, steps: steps)
            let cells = Double(LatticeShape.standard(dimension: dimension, resolution: resolution).totalCount)
            print(String(format: "STEP %dD %5d  cells %9.0f  cubic %8.3f ms (%.2f ns/cell)  gravity %8.3f ms", dimension, resolution, cells, cubic, cubic * 1e6 / cells, jeans))
            XCTAssertGreaterThan(cubic, 0)
        }
    }
}
