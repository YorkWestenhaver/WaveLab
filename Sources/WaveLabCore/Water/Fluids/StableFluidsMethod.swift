import Foundation

public extension WaterView {
    /// A flow seen from above, on a lattice of square cells. `buffers[0]`
    /// holds one float4 per cell, x fastest: (first ink, second ink, both in
    /// 0...1, vorticity in 1/s, the cell's kind: 0 fluid, 1 open, 2 or more
    /// solid). `buffers[1]` holds the velocity at each cell's centre as a
    /// float2, in m/s. `scalars` are (length x, length y, in metres; a speed
    /// and a vorticity that count as large for this state; 1 when the box is
    /// periodic and may be drawn repeated; centre x, centre y and radius of a
    /// round obstacle, in metres from the centre of the box, radius 0 for none).
    static let flow = WaterView(key: "flow")
}

/// Stable Fluids (Stam, 1999): incompressible flow in two dimensions, with
/// two inks carried along to show it.
///
///     u_t + (u·∇)u = −∇p + ν∇²u,    ∇·u = 0
///
/// Each step traces every value back along the flow, which is stable for any
/// step length, then diffuses and removes whatever flux the result has out of
/// each cell. In a periodic box the last two are exact, one multiplication
/// per wavevector; with walls they are a few relaxation sweeps and a
/// multigrid pressure solve.
public struct StableFluidsMethod: WaterMethod {
    /// Height of the box in metres. Its length is this times the `aspect` parameter.
    static let height = 2.0
    static let cylinderDiameter = 0.15 * height
    /// Wavenumber the decaying turbulence starts around: ten eddies of each sign across the height.
    static let turbulencePeak = 2 * Double.pi * 10 / height

    public let id = "stable_fluids"
    public let name = "Stable Fluids (incompressible Navier–Stokes)"
    public let shortName = "Stable Fluids"
    public let tagline = "Trace the flow back a step, then remove whatever would compress it"
    public let supportedDimensions = [2]
    public let tier = WaterTier.game

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "fluid_incompressible",
                latex: #"\nabla\cdot\mathbf{u}=0,"#,
                name: "Incompressibility",
                role: "As much flows into every cell as out of it",
                explanation: #"Water does not compress, so the velocity $\mathbf{u}$ has no divergence. This is a constraint, not an equation of motion: the pressure is whatever it takes to keep it."#,
                analogy: #"The chart plots the largest flux left out of any cell after a step, against the flow speed."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "fluid_dt",
                latex: #"\partial_t\mathbf{u}"#,
                name: "Acceleration",
                role: "Change of the velocity at a fixed point",
                explanation: #"The velocity field $\mathbf{u}(x,y,t)$ is the whole state. The two inks are carried by it and change nothing."#,
                analogy: #"Drag across the water to push it; click to fire a puff."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "fluid_advection",
                latex: #"+\,(\mathbf{u}\cdot\nabla)\,\mathbf{u}"#,
                name: "Advection",
                role: "The flow carries its own momentum",
                explanation: #"Each step asks where the water now at a point came from, one step ago, and copies the velocity found there. Looking backwards is stable for any step length; a second, forward trace corrects most of the blur."#,
                analogy: #"It moves kinetic energy around without creating any. This term makes vortices roll up and turbulence cascade."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "fluid_pressure",
                latex: #"+\,\nabla p"#,
                name: "Pressure",
                role: "Pushes back wherever the flow would pile up",
                explanation: #"After advection the velocity has some divergence. Solving $\nabla^2 p=\nabla\cdot\mathbf{u}$ and subtracting $\nabla p$ removes it: a projection onto the flows that conserve volume."#,
                analogy: #"Round an obstacle the equation is solved by multigrid; in a periodic box it is one division per wavevector."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "fluid_viscosity",
                latex: #"-\,\nu\,\nabla^2\mathbf{u}"#,
                name: "Viscosity",
                role: "Friction between neighbouring layers",
                explanation: #"It smooths the velocity and turns motion into heat. Its strength against advection is the Reynolds number $\mathrm{Re}=U\ell/\nu$: small is syrup, large is turbulence."#,
                analogy: #"At a wall the water sticks, and the sheared layer this leaves is where every vortex behind an obstacle is born."#,
                highlight: .trapOrExpansion
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "fluid_energy",
                latex: #"\tfrac{d}{dt}\,\tfrac12\overline{|\mathbf{u}|^2}"#,
                name: "Kinetic energy",
                role: "Only viscosity can remove it",
                explanation: #"$E=\tfrac12\overline{|\mathbf{u}|^2}$ per unit mass, averaged over the box. Advection and pressure move it around; in a periodic box nothing adds any."#,
                analogy: #"A grid scheme also loses a little to interpolation, which acts like extra viscosity at the smallest scales."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "fluid_enstrophy",
                latex: #"-\,\nu\,\overline{\omega^2}"#,
                name: "Enstrophy",
                role: "How much the water spins",
                explanation: #"The vorticity is $\omega=\partial_x v-\partial_y u$ and the enstrophy is $Z=\tfrac12\overline{\omega^2}$. Energy is lost at the rate $2\nu Z$. The chart plots $Z\ell^2$, which is an energy."#,
                analogy: #"In two dimensions enstrophy cascades to small scales while energy gathers in ever larger vortices."#,
                highlight: .trapOrExpansion
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "fluid_projection",
                latex: #"\hat{\mathbf{u}}\leftarrow\left(I-\frac{\mathbf{k}\,\mathbf{k}^{T}}{k^2}\right)\hat{\mathbf{u}}"#,
                name: "Projection in Fourier space",
                role: "Exact in a periodic box",
                explanation: #"For each wavevector the pressure removes the part of $\hat{\mathbf{u}}$ along $\mathbf{k}$, which is the part that compresses. What is left has no divergence to rounding."#,
                analogy: #"The spectrum chart shows the speed held in each shell of $|\mathbf{k}|$."#,
                highlight: .dispersionSpectrum
            ),
            EquationToken(
                id: "fluid_decay",
                latex: #"\hat{\mathbf{u}}\leftarrow e^{-\nu k^2\Delta t}\,\hat{\mathbf{u}}"#,
                name: "Diffusion in Fourier space",
                role: "Exact for any step",
                explanation: #"Viscosity damps each wave at the rate $\nu k^2$, so a step multiplies its amplitude by $e^{-\nu k^2\Delta t}$. A single Taylor–Green vortex therefore loses energy as $e^{-4\nu k^2 t}$, which is tested."#,
                analogy: #"Short waves go first: the fine structure fades and the large vortices remain."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "reynolds", latex: #"\mathrm{Re}"#, label: "Reynolds number", range: 20...4000, step: 20, defaultValue: 150, format: "%.0f",
                                help: "Advection against viscosity, U ℓ / ν, with ℓ the size the scenario names. Below about 47 the wake of a cylinder stays steady."),
            ParameterDescriptor(id: "speed", latex: "U", label: "Speed (m/s)", range: 0.2...2, step: 0.1, defaultValue: 1, format: "%.1f",
                                requiresReset: true, role: .seedWavenumber, help: "The stream past the obstacle, or the speed the flow starts with."),
            ParameterDescriptor(id: "aspect", latex: #"L_x/L_y"#, label: "Box length over height", range: 1...2, step: 1, defaultValue: 1, format: "%.0f",
                                requiresReset: true, help: "1 is a square box, 2 a box twice as long as it is high.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            WaterScenario.cylinder.preset(["reynolds": 150, "speed": 1, "aspect": 2]),
            WaterScenario.turbulence.preset(["reynolds": 2000, "speed": 1, "aspect": 1]),
            WaterScenario.vortexPair.preset(["reynolds": 2000, "speed": 1, "aspect": 1]),
            WaterScenario.jet.preset(["reynolds": 2000, "speed": 1, "aspect": 2]),
            WaterScenario.taylorGreen.preset(["reynolds": 500, "speed": 1, "aspect": 1])
        ]
    }

    public var series: [DiagnosticSeries] {
        [
            DiagnosticSeries(id: "kinetic", latex: "E", name: "Kinetic energy", role: .kinetic, format: "%.4f"),
            DiagnosticSeries(id: "enstrophy", latex: #"Z\ell^2"#, name: "Enstrophy", role: .other, format: "%.4f"),
            DiagnosticSeries(id: "divergence", latex: #"\max|\nabla\cdot\mathbf{u}|\,h/U"#, name: "Divergence left", role: .potential, format: "%.1e")
        ]
    }

    public func resolutions(dimension: Int) -> [Int] { [128, 256, 512, 1024] }
    public func defaultResolution(dimension: Int) -> Int { 512 }

    public func resolutionLabel(_ resolution: Int, dimension: Int) -> String? { "\(resolution)" }

    public func resolutionNote(_ resolution: Int, dimension: Int, _ p: ParameterValues) -> String? {
        let shape = lattice(dimension: dimension, resolution: resolution, p)
        return String(format: "%d × %d cells, each %.1f mm across.", shape.extents[0], shape.extents[1], 1000 * shape.dx(axis: 0))
    }

    /// `resolution` cells along the box's length, and square cells.
    public func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape {
        let aspect = p["aspect"] >= 1.5 ? 2 : 1
        return LatticeShape(extents: [resolution, resolution / aspect], lengths: [Float(Self.height) * Float(aspect), Float(Self.height)])
    }

    public func spectrumTarget(k: Double, binWidth: Double, _ p: ParameterValues, scenario: WaterScenario) -> Double? {
        guard scenario == .turbulence else { return nil }
        let peak = Self.turbulencePeak
        let energy = 4 * p["speed"] * p["speed"] * pow(k, 3) / pow(peak, 4) * exp(-2 * k * k / (peak * peak))
        return (2 * energy * binWidth).squareRoot()
    }

    public func note(_ p: ParameterValues, scenario: WaterScenario) -> String? {
        let length = Self.referenceLength(scenario)
        let viscosity = Self.viscosity(p, scenario: scenario)
        switch scenario {
        case .cylinder:
            return String(format: #"Diameter $\ell$ = %.2f m, $\nu=U\ell/\mathrm{Re}$ = %.1e m²/s. Vortices are shed above $\mathrm{Re}\approx 47$, at $\mathrm{St}=f\ell/U\approx 0.2$"#,
                          length, viscosity)
        case .taylorGreen:
            let k = 2 * Double.pi / Self.height
            return String(format: #"Vortex width $\ell$ = %.2f m. Energy falls as $e^{-4\nu k^2 t}$: it halves every %.1f s"#, length, log(2) / (4 * viscosity * k * k))
        case .turbulence:
            return String(format: #"Eddies start $\ell$ = %.2f m across and merge: the red line is the spectrum they start from"#, length)
        case .vortexPair:
            return String(format: #"Two pairs %.2f m across. Each pair carries itself along; when they meet they swap partners"#, length)
        case .jet:
            return String(format: #"A stream $\ell$ = %.2f m wide through still water. Its sheared edges roll up"#, length)
        default:
            return nil
        }
    }

    public func makeSolver(context: GPUContext) throws -> any WaterSolver {
        try StableFluidsSolver(context: context)
    }

    // MARK: - Formulas shared with the solver

    /// The length ℓ in each scenario's Reynolds number, in metres.
    static func referenceLength(_ scenario: WaterScenario) -> Double {
        switch scenario {
        case .taylorGreen: return 0.5 * height
        case .turbulence: return Double.pi / turbulencePeak
        case .vortexPair: return 0.11 * height
        case .jet: return 0.1 * height
        default: return cylinderDiameter
        }
    }

    static func viscosity(_ p: ParameterValues, scenario: WaterScenario) -> Double {
        p["speed"] * referenceLength(scenario) / p["reynolds"]
    }
}
