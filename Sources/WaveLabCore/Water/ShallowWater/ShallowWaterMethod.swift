import Foundation

/// Shallow water on a height field: the Saint-Venant equations over a bed b,
///
///     h_t + ∇·(h u) = 0,    (h u)_t + ∇·(h u⊗u) + ∇(g h²/2) = −g h ∇b
///
/// What games run for rivers, floods and shores: the water is one column per
/// cell, so it cannot overturn, but it floods dry ground, piles up into bores
/// and runs up a beach. Solved by a second-order finite-volume scheme: the
/// central-upwind flux of Kurganov and Petrova (2007) with the hydrostatic
/// reconstruction of Audusse et al. (2004) at the faces. A lake at rest stays
/// at rest, shore included, and the depth never goes negative.
public struct ShallowWaterMethod: WaterMethod {
    public static let gravity = 9.81
    /// Side of the box, metres.
    static let box: Float = 64

    public let id = "shallow_water"
    public let name = "Shallow Water (Saint-Venant, finite volume)"
    public let shortName = "Shallow Water"
    public let tagline = "A column of water per cell over a bed: floods, bores and beaches"
    public let supportedDimensions = [2]
    public let tier = WaterTier.game
    public let conservedSeries: Int? = 3

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "sw_mass",
                latex: #"h_t+\nabla\cdot(h\mathbf{u})=0,"#,
                name: "Conservation of volume",
                role: "Depth changes only by water flowing in or out",
                explanation: #"$h$ is the depth of the column over each point of the bed and $\mathbf{u}$ its velocity, the same from bed to surface. What leaves one cell enters its neighbour, so the total volume holds to rounding."#,
                analogy: #"The surface is at $\eta=h+b$, with $b$ the height of the bed."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "sw_dt",
                latex: #"(h\mathbf{u})_t"#,
                name: "Momentum",
                role: "Rate of change of the column's momentum",
                explanation: #"The second equation is Newton's law for the column: its momentum $h\mathbf{u}$ changes by what the flow carries in, by the pressure of deeper water beside it, and by the slope of the bed under it."#,
                analogy: #"Depth plays the part of density in a gas."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "sw_advection",
                latex: #"+\,\nabla\cdot(h\mathbf{u}\otimes\mathbf{u})"#,
                name: "Advection",
                role: "The flow carries its own momentum",
                explanation: #"Fast water overtakes slow water ahead of it. This is what steepens a wave front until it becomes a bore, a moving step in depth."#,
                analogy: #"The same term shapes a traffic jam: the back of the queue is a shock."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "sw_pressure",
                latex: #"+\,\nabla\big(\tfrac12 g h^2\big)"#,
                name: "Hydrostatic pressure",
                role: "Deep water pushes towards shallow",
                explanation: #"The pressure under still water grows with depth, and summed over a column it is $\tfrac12 g h^2$. Its gradient drives every wave here, at the speed $\sqrt{gh}$."#,
                analogy: #"Remove a dam and this term alone sets the water moving."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "sw_bed",
                latex: #"+\,g h\,\nabla b"#,
                name: "Bed slope",
                role: "The bed pushes back on the water above it",
                explanation: #"Over an uneven bed the pressure term is not zero even in a still lake; this term cancels it exactly there. The scheme keeps that balance to rounding, so a lake at rest stays at rest."#,
                analogy: #"A beach slows a wave, which is why it steepens and breaks."#,
                highlight: .gravityPotential
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "sw_E",
                latex: "E",
                name: "Energy",
                role: "Constant in smooth flow, lost at bores",
                explanation: #"The mean over the box, per unit density. Smooth flow keeps it, but a bore turns some of it into turbulence the equations do not follow, at the rate $g\,(h_2-h_1)^3/(4h_1h_2)$ per unit of flow through it."#,
                analogy: #"Volume is what holds: watch its drift on the chart, not this."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "sw_Ekin",
                latex: #"\tfrac12 h|\mathbf{u}|^2"#,
                name: "Kinetic energy",
                role: "Motion of the columns",
                explanation: #"Zero behind a dam, then growing as the water falls and runs."#,
                analogy: #"In a travelling wave it equals the potential part."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "sw_Epot",
                latex: #"+\,\tfrac12 g\eta^2"#,
                name: "Potential energy",
                role: "Water held above the still level",
                explanation: #"Measured from the still-water level $\eta=0$. Over ground that stands above that level only the water's own height above the ground counts."#,
                analogy: #"A full reservoir is all potential energy."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "sw_speed",
                latex: #"c=\sqrt{g h}"#,
                name: "Wave speed",
                role: "Every wavelength travels at the same speed",
                explanation: #"Long waves on shallow water do not disperse, $\omega=ck$: all move at the same speed, faster where it is deeper. A crest therefore outruns its own trough and the wave leans forward."#,
                analogy: #"A tsunami crosses a 4 km deep ocean at 200 m/s for this reason."#,
                highlight: .dispersionSpectrum
            ),
            EquationToken(
                id: "sw_froude",
                latex: #"\mathrm{Fr}=|\mathbf{u}|/c"#,
                name: "Froude number",
                role: "Flow speed over wave speed",
                explanation: #"Below one, waves can travel upstream; above one the flow outruns them, as air does past a supersonic aircraft. A bore is where the flow drops from above one to below it."#,
                analogy: #"The thin fast sheet in a sink is above one; the ring where it thickens is a standing bore."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "depth", latex: "h_0", label: "Still depth (m)", range: 0...6, step: 0.25, defaultValue: 2,
                                requiresReset: true, role: .confinement, help: "Depth of the still water over the lowest part of the bed. Zero leaves the floor dry."),
            ParameterDescriptor(id: "height", latex: "a", label: "Release height (m)", range: 0.1...6, step: 0.1, defaultValue: 2, format: "%.1f",
                                requiresReset: true, role: .seedWavenumber, help: "How far the released water stands above the still level: the reservoir, the bump or the wave crest."),
            ParameterDescriptor(id: "slope", latex: "s", label: "Bed slope", range: 0...0.3, step: 0.01, defaultValue: 0,
                                requiresReset: true, help: "Rise of the bed per metre: the floor past the dam, the tilt of the pond, the beach, the island's flank or the coast."),
            ParameterDescriptor(id: "friction", latex: "n", label: "Bed roughness", range: 0...0.06, step: 0.005, defaultValue: 0, format: "%.3f",
                                help: "Manning's coefficient. Friction grows as the water thins, so it slows a flood's tip and the wash on a beach most.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            WaterScenario.damBreak.preset(["depth": 1, "height": 4, "slope": 0, "friction": 0]),
            WaterScenario.bore.preset(["depth": 0.5, "height": 4, "slope": 0, "friction": 0]),
            WaterScenario.drop.preset(["depth": 2, "height": 1.5, "slope": 0, "friction": 0]),
            WaterScenario.beach.preset(["depth": 2, "height": 0.5, "slope": 0.06, "friction": 0.02]),
            WaterScenario.island.preset(["depth": 2, "height": 0.6, "slope": 0.25, "friction": 0.01]),
            WaterScenario.tsunami.preset(["depth": 4, "height": 0.6, "slope": 0.08, "friction": 0.02])
        ]
    }

    public var series: [DiagnosticSeries] {
        [
            DiagnosticSeries(id: "kinetic", latex: #"E_{\mathrm{kin}}"#, name: "Kinetic energy", role: .kinetic),
            DiagnosticSeries(id: "potential", latex: #"E_{\mathrm{pot}}"#, name: "Potential energy", role: .potential),
            DiagnosticSeries(id: "total", latex: "E", name: "Energy", role: .total),
            // As the mean depth over the side of the box, so that it shares a scale with the energies.
            DiagnosticSeries(id: "volume", latex: #"\bar h/L"#, name: "Volume", format: "%.5f")
        ]
    }

    public func resolutions(dimension: Int) -> [Int] { [128, 256, 512, 1024] }
    public func defaultResolution(dimension: Int) -> Int { 512 }

    public func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape {
        LatticeShape(extents: [resolution, resolution], lengths: [Self.box, Self.box])
    }

    public func note(_ p: ParameterValues, scenario: WaterScenario) -> String? {
        let g = Self.gravity
        let depth = p["depth"], height = p["height"]
        switch scenario {
        case .damBreak, .bore:
            let exact = DamBreak(left: depth + height, right: depth)
            let whole = scenario == .bore ? "A whole dam would send" : "On a level floor:"
            return exact.right > 0
                ? String(format: #"\#(whole) a bore $h_m$ = %.2f m high at $S$ = %.1f m/s"#, exact.middle, exact.front)
                : String(format: #"\#(whole) a tip running at $2\sqrt{g h}$ = %.1f m/s over the dry floor"#, exact.front)
        case .drop:
            return String(format: #"Rings spread at $\sqrt{g h_0}$ = %.1f m/s and return from the walls"#, (g * depth).squareRoot())
        case .beach, .island:
            guard depth > 0 else { return nil }
            return String(format: #"Offshore speed $\sqrt{g h_0}$ = %.1f m/s; a crest %.1f m high runs %.0f%% faster"#,
                          (g * depth).squareRoot(), height, 100 * (3 * (1 + height / depth).squareRoot() - 3))
        case .tsunami:
            return String(format: #"$\sqrt{g h}$ falls from %.1f m/s to %.1f m/s over the shelf, so the wave shortens and grows"#,
                          (g * depth).squareRoot(), (g * 0.25 * depth).squareRoot())
        default:
            return nil
        }
    }

    public func makeSolver(context: GPUContext) throws -> any WaterSolver {
        try ShallowWaterSolver(context: context)
    }
}

/// The exact solution of a dam break on a level floor: water of depth `left`
/// at rest behind a wall and of depth `right` in front of it, the wall
/// removed at t = 0. Stoker's solution for a wet floor, Ritter's for a dry
/// one. Everything depends on ξ = x / t alone.
struct DamBreak {
    let left: Double
    let right: Double
    /// Depth and speed of the plateau between the rarefaction and the bore.
    /// Zero depth on a dry floor, where the rarefaction runs out to nothing.
    let middle: Double
    let flow: Double
    /// Speed of the bore, or of the tip on a dry floor.
    let front: Double

    private static let g = ShallowWaterMethod.gravity

    init(left: Double, right: Double) {
        self.left = left
        self.right = max(right, 0)
        let g = Self.g
        let leftSpeed = (g * left).squareRoot()
        guard right > 0 else {
            (middle, flow, front) = (0, 2 * leftSpeed, 2 * leftSpeed)
            return
        }
        guard left > right else {
            (middle, flow, front) = (left, 0, leftSpeed)
            return
        }
        // The plateau is where the flow out of the rarefaction equals the
        // flow behind the bore. The difference falls steadily with depth.
        func behindBore(_ h: Double) -> Double { (h - right) * (g * (h + right) / (2 * h * right)).squareRoot() }
        var low = right, high = left
        for _ in 0..<60 {
            let h = 0.5 * (low + high)
            if 2 * (leftSpeed - (g * h).squareRoot()) > behindBore(h) { low = h } else { high = h }
        }
        middle = 0.5 * (low + high)
        flow = behindBore(middle)
        front = middle * flow / (middle - right)
    }

    /// Seconds for which the solution holds in a box with walls `upstream`
    /// and `downstream` of the dam: until the first wave reaches one.
    func validity(upstream: Double, downstream: Double) -> Double {
        min(upstream / (Self.g * left).squareRoot(), downstream / front)
    }

    func depth(xi: Double) -> Double {
        let leftSpeed = (Self.g * left).squareRoot()
        if xi <= -leftSpeed { return left }
        if xi >= front { return right }
        let tail = flow - (Self.g * middle).squareRoot()
        if xi >= tail { return middle }
        let c = (2 * leftSpeed - xi) / 3
        return c * c / Self.g
    }
}
