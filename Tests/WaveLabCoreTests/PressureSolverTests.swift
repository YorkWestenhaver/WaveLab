import XCTest
import Metal
@testable import WaveLabCore

final class PressureSolverTests: XCTestCase {
    private enum RightHandSide {
        /// A uniform stream meeting the obstacle: flux only where a face is blocked.
        case stream
        /// Independent values in −1...1, with no structure a coarse grid can see.
        case noise
    }

    /// A tunnel with solid walls one cell thick, an open end and a round
    /// obstacle, which is given its own kind of solid.
    private func tunnel(_ nx: Int, _ ny: Int, _ rightHandSide: RightHandSide) throws -> PressureSolver {
        let obstacle = PressureSolver.Kind.solid + 1
        let kinds = Lab.context.device.makeBuffer(length: nx * ny, options: .storageModeShared)!
        let bytes = kinds.contents().bindMemory(to: UInt8.self, capacity: nx * ny)
        for y in 0..<ny {
            for x in 0..<nx {
                let dx = Double(x) - 0.25 * Double(nx), dy = Double(y) - 0.5 * Double(ny)
                var kind = PressureSolver.Kind.fluid
                if x == 0 || y == 0 || y == ny - 1 { kind = PressureSolver.Kind.solid }
                if dx * dx + dy * dy < pow(0.08 * Double(ny), 2) { kind = obstacle }
                if x == nx - 1 { kind = PressureSolver.Kind.open }
                bytes[y * nx + x] = kind
            }
        }
        let solver = try PressureSolver(context: Lab.context, shape: LatticeShape(extents: [nx, ny], lengths: [Float(nx), Float(ny)]), kinds: kinds)
        let b = solver.rightHandSide.contents().bindMemory(to: Float.self, capacity: nx * ny)
        var state: UInt64 = 0x9E3779B97F4A7C15
        for y in 0..<ny {
            for x in 0..<nx {
                switch rightHandSide {
                case .stream:
                    b[y * nx + x] = (bytes[y * nx + (x + 1) % nx] == obstacle ? 0 : 1) - (bytes[y * nx + (x + nx - 1) % nx] == obstacle ? 0 : 1)
                case .noise:
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    b[y * nx + x] = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
                }
            }
        }
        return solver
    }

    private func run(_ solver: PressureSolver, setup: Bool = false, cycles: Int) -> (residual: Float, milliseconds: Double) {
        let commands = Lab.context.queue.makeCommandBuffer()!
        let encoder = commands.makeComputeCommandEncoder()!
        if setup { solver.encodeKindsChanged(encoder) }
        solver.encodeSolve(encoder, cycles: cycles)
        solver.encodeResidual(encoder)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return (solver.residual, (commands.gpuEndTime - commands.gpuStartTime) * 1000)
    }

    /// The largest residual after each of `count` cycles from a zero first guess, over the first one.
    private func history(_ solver: PressureSolver, cycles count: Int) -> [Float] {
        let start = run(solver, setup: true, cycles: 0).residual
        XCTAssertGreaterThan(start, 0.5)
        return (0..<count).map { _ in run(solver, cycles: 1).residual / start }
    }

    func testCyclesConvergeOnAStreamPastAnObstacle() throws {
        for (nx, ny) in [(512, 256), (1024, 512), (1024, 1024)] {
            let solver = try tunnel(nx, ny, .stream)
            let residuals = history(solver, cycles: 10)
            let cost = (0..<5).map { _ in run(solver, cycles: 4).milliseconds / 4 }.min()!
            print(String(format: "PRESSURE %d x %d  stream  residual after each cycle %@  %.3f ms a cycle", nx, ny,
                         residuals.map { String(format: "%.1e", $0) }.joined(separator: " "), cost))
            XCTAssertLessThan(residuals[3], 0.25)
            XCTAssertLessThan(residuals[9], 0.02)
        }
    }

    /// Noise is the hardest right-hand side: the coarse corrections are
    /// large and rough, and the first cycle raises the largest residual
    /// before the later ones bring it down.
    func testCyclesConvergeOnNoise() throws {
        let solver = try tunnel(512, 256, .noise)
        let residuals = history(solver, cycles: 10)
        print("PRESSURE 512 x 256  noise  residual after each cycle " + residuals.map { String(format: "%.1e", $0) }.joined(separator: " "))
        XCTAssertLessThan(residuals[9], 0.05)
        XCTAssertTrue(zip(residuals.dropFirst(), residuals.dropFirst(2)).allSatisfy { $1 < $0 }, "every cycle after the first makes progress")
    }
}
