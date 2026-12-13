import Foundation

public extension WaterView {
    /// Particles in a vertical slice of a tank. `buffers` hold one float4
    /// per particle of position (x along the tank, y up, metres from the
    /// tank's centre), one float4 per particle of velocity in metres per
    /// second, and one float per particle of density over rest density.
    /// `scalars` are (tank length, tank height, rest spacing, smoothing
    /// radius, a speed that counts as fast), in metres and metres per
    /// second. `count` is the number of particles.
    static let particleSlice = WaterView(key: "particle_slice")
}

/// Position-based fluids (Macklin and Müller, 2013): water as particles that
/// are moved, a few passes per step, until none sits in water denser than
/// water at rest.
///
///     dv/dt + ∇p / ρ₀ − g = 0,    C_i = ρ_i / ρ₀ − 1 ≤ 0
///
/// The pressure is never computed: it is the multiplier of the constraint,
/// applied as a change of position. The method is unconditionally stable and
/// dissipates energy, which is why games use it for water that splashes.
///
/// It runs in a vertical slice of a tank. The kernels and the cell index
/// also run in three dimensions, but the method does not offer three: there
/// is no view for a full tank yet, and water at rest in one does not come
/// to rest as it does in a slice.
public struct ParticleFluidMethod: WaterMethod {
    public let id = "particles"
    public let name = "Position-Based Fluids (particles)"
    public let shortName = "Particles"
    public let tagline = "Particles moved each step until none is squeezed: water that splashes and breaks"
    public let supportedDimensions = [2]
    public let tier = WaterTier.game
    public let resolutionHeading = "PARTICLES"
    public let spectrumHeading = "CONSTRAINT"

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "pbf_dv",
                latex: #"\frac{d\mathbf{v}_i}{dt}"#,
                name: "Acceleration of a particle",
                role: "Each particle is a parcel of water",
                explanation: #"The water is cut into particles of equal mass, each with a position $\mathbf{x}_i$ and a velocity $\mathbf{v}_i$. This is the momentum equation of an inviscid fluid, written for one of them."#,
                analogy: #"A step predicts $\mathbf{x}_i^*=\mathbf{x}_i+\Delta t\,\mathbf{v}_i+\Delta t^2\,\mathbf{g}$, corrects it, and takes $\mathbf{v}_i=(\mathbf{x}_i^*-\mathbf{x}_i)/\Delta t$."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "pbf_pressure",
                latex: #"+\,\frac{1}{\rho_0}\nabla p"#,
                name: "Pressure",
                role: "Whatever keeps the water from being squeezed",
                explanation: #"Pressure is never computed. It is the multiplier $\lambda_i$ of the density constraint, and it acts by moving particles apart within a step, not by accelerating them."#,
                analogy: #"Each pass carries it a few particles further, so deep water is slightly springy. Shorter steps stiffen it faster than more passes do."#,
                highlight: .dispersionSpectrum
            ),
            EquationToken(
                id: "pbf_gravity",
                latex: #"-\,\mathbf{g}"#,
                name: "Gravity",
                role: "The only force",
                explanation: #"Everything on screen is gravity acting on water that cannot be compressed: the collapse of a column, the run of its front at up to $2\sqrt{g h_0}$, the splash at the far wall."#,
                analogy: #"Lower it and the same collapse plays in slow motion: times scale as $\sqrt{L/g}$."#,
                highlight: .gravityPotential
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "pbf_E",
                latex: "E",
                name: "Energy per kilogram",
                role: "Falls: the method dissipates",
                explanation: #"The sum of the two parts, averaged over the particles. It falls wherever water collides with water or with a wall, and through the viscosity; it rises only when something outside pushes."#,
                analogy: #"A dam break ends with the water at rest and $E$ at its floor, $\tfrac12 g\bar{h}$ for a pool of depth $\bar{h}$."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "pbf_Ekin",
                latex: #"\tfrac{1}{2}\,\overline{|\mathbf{v}|^2}"#,
                name: "Kinetic energy",
                role: "Motion of the particles",
                explanation: #"The mean of $\tfrac12|\mathbf{v}_i|^2$ over the particles, in joules per kilogram of water."#,
                analogy: #"Water that has fallen a height $z$ carries $g z$ of it."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "pbf_Epot",
                latex: #"+\,g\,\overline{y}"#,
                name: "Potential energy",
                role: "Height of the water above the floor",
                explanation: #"$g$ times the mean height of the particles above the tank's floor."#,
                analogy: #"A column of height $h_0$ starts with $\tfrac12 g h_0$ and none of the other kind."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "pbf_constraint",
                latex: #"\rho_i\le\rho_0"#,
                name: "Density constraint",
                role: "No particle in water denser than water at rest",
                explanation: #"$\rho_i=\sum_j m\,W(|\mathbf{x}_i-\mathbf{x}_j|,h)$ sums a smooth kernel over the particles within the radius $h$. A grid of cells of side $h$, rebuilt every step by a counting sort, finds them."#,
                analogy: #"At a free surface the density falls short and the constraint goes slack. That is what lets the water splash and break."#,
                highlight: .dispersionSpectrum
            ),
            EquationToken(
                id: "pbf_correction",
                latex: #"\Delta\mathbf{x}_i=\sum_j(\lambda_i+\lambda_j)\,\nabla W_{ij}"#,
                name: "Position correction",
                role: "How the constraint moves the particles",
                explanation: #"With $C_i=\rho_i/\rho_0-1$, the multiplier $\lambda_i=-C_i/(2\sum_k|\nabla_k C_i|^2)$ is half a Newton step towards $C_i=0$: half, because every particle takes its step at the same time as its neighbours."#,
                analogy: #"A short-range push $s_{ij}=-k\,(W_{ij}/W(0.2h))^4$ is added to $\lambda_i+\lambda_j$ to stop particles pairing up."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "gravity", latex: "g", label: "Gravity (m/s²)", range: 1...25, step: 0.5, defaultValue: 9.8, format: "%.1f",
                                help: "Downward acceleration. The Moon is 1.6, Jupiter 24.8."),
            ParameterDescriptor(id: "passes", latex: "n", label: "Constraint passes", range: 1...8, step: 1, defaultValue: 1, format: "%.0f",
                                help: "Passes of the density constraint per step. More passes allow longer steps; one pass and short steps reach the same stiffness for the least work."),
            ParameterDescriptor(id: "viscosity", latex: "c", label: "Viscosity", range: 0...0.5, step: 0.01, defaultValue: 0.04,
                                help: "Share of its neighbours' mean velocity a particle takes on per frame (XSPH). 0 is the liveliest."),
            ParameterDescriptor(id: "pump", latex: "U", label: "Pump speed (m/s)", range: 0...20, step: 0.5, defaultValue: 0, format: "%.1f",
                                help: "Speed of a jet driven up from the middle of the floor. 0 turns the pump off."),
            ParameterDescriptor(id: "tank", latex: "L", label: "Tank length (m)", range: 2...40, step: 1, defaultValue: 12, format: "%.0f",
                                requiresReset: true, role: .confinement, help: "The tank is half as tall as it is long. Everything scales with it: times as its square root.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            WaterScenario.damBreak.preset(["pump": 0], summary: "A column of water held against the left wall, twice as tall as it is wide, released at once onto a dry floor."),
            WaterScenario.drop.preset(["pump": 0], summary: "A round blob of water released above a still pool."),
            WaterScenario.slosh.preset(["pump": 0]),
            WaterScenario.doubleDam.preset(["pump": 0]),
            WaterScenario.fountain.preset(["pump": 10])
        ]
    }

    public var series: [DiagnosticSeries] {
        [
            DiagnosticSeries(id: "kinetic", latex: #"E_{\mathrm{kin}}"#, name: "Kinetic energy", role: .kinetic, format: "%.2f"),
            DiagnosticSeries(id: "potential", latex: #"E_{\mathrm{pot}}"#, name: "Potential energy", role: .potential, format: "%.2f"),
            DiagnosticSeries(id: "total", latex: "E", name: "Energy", role: .total, format: "%.2f"),
            DiagnosticSeries(id: "density_error", latex: #"\overline{C^{+}}"#, name: "Density error", format: "%.2f%%")
        ]
    }

    // MARK: - Resolution

    /// The resolution is the number of particles, to within the few that the
    /// starting lattice gains or loses at the edges of the water.
    public func resolutions(dimension: Int) -> [Int] { [16384, 65536, 262144] }
    public func defaultResolution(dimension: Int) -> Int { 65536 }

    public func resolutionLabel(_ resolution: Int, dimension: Int) -> String? { "\(resolution / 1024)k" }

    public func resolutionNote(_ resolution: Int, dimension: Int, _ p: ParameterValues) -> String? {
        let tank = ParticleTank(shape: lattice(dimension: dimension, resolution: resolution, p))
        return String(format: "Particles %.1f cm apart, each feeling its neighbours within %.1f cm.", 100 * tank.lattice.spacing, 100 * tank.smoothing)
    }

    /// The tank at one site per rest spacing: `lengths` are its sides in
    /// metres, twice as long as tall, and a tank full of water at rest would
    /// hold one particle per site. The water fills one eighth of it, so the
    /// particle count is one eighth of the sites. The neighbour search has
    /// its own, coarser grid, with cells one smoothing radius wide.
    public func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape {
        let sites = Double(resolution) / Double(ParticleTank.waterShare)
        let across = Int((2 * sites).squareRoot().rounded())
        let length = Float(p["tank"])
        return LatticeShape(extents: [across, across / 2], lengths: [length, length / 2])
    }

    public func note(_ p: ParameterValues, scenario: WaterScenario) -> String? {
        let g = p["gravity"]
        let tank = ParticleTank(shape: lattice(dimension: 2, resolution: defaultResolution(dimension: 2), p))
        switch scenario {
        case .damBreak:
            let column = 2 * Double(tank.damWidth)
            return String(format: #"Column $h_0$ = %.1f m. Shallow-water theory caps the front at $2\sqrt{g h_0}$ = %.1f m/s"#, column, 2 * (g * column).squareRoot())
        case .drop:
            let fall = Double(tank.blobFall)
            return String(format: #"The blob falls %.1f m and lands at $\sqrt{2 g z}$ = %.1f m/s"#, fall, (2 * g * fall).squareRoot())
        case .slosh:
            let k = Double.pi / Double(tank.length)
            let omega = (g * k * tanh(k * Double(tank.restLevel))).squareRoot()
            return String(format: #"Lowest mode of the tank: $\omega^2=g k\tanh(k\bar{h})$ with $k=\pi/L$, period %.1f s"#, 2 * Double.pi / omega)
        case .fountain:
            return String(format: #"A jet leaving at $U$ rises $U^2/2g$ = %.1f m"#, p["pump"] * p["pump"] / (2 * g))
        default:
            return nil
        }
    }

    public func makeSolver(context: GPUContext) throws -> any WaterSolver {
        try ParticleFluidSolver(context: context)
    }
}
