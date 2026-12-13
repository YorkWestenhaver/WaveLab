import Foundation

/// Water waves that act on each other: the high-order spectral method of West
/// et al. (1987) and Dommermuth and Yue (1987) for potential flow under a
/// free surface, in Zakharov's variables,
///
///     η_t = (1 + |∇η|²) W − ∇φ·∇η,    φ_t = −g η − ½|∇φ|² + ½ (1 + |∇η|²) W²
///
/// with φ the velocity potential on the surface and W the vertical velocity
/// there, expanded in powers of η to order M = 3. That order keeps the
/// four-wave interactions: the Stokes correction to the wave speed, the
/// Benjamin–Feir instability and the slow exchange of energy across a
/// spectrum. Dropping the products leaves the FFT ocean, and the cubic
/// Schrödinger equation on the Simulation page is the envelope of what is
/// kept.
///
/// It starts from the states the FFT ocean builds, so a compare pane shows
/// linear beside nonlinear from one start. It cannot follow a wave that
/// overturns; it stops and says so.
public struct HOSWavesMethod: WaterMethod {
    public let id = "hos_waves"
    public let name = "High-Order Spectral Waves (nonlinear potential flow)"
    public let shortName = "HOS Waves"
    public let tagline = "The same sea with its waves acting on each other, to third order in their steepness"
    public let supportedDimensions = [2]
    public let tier = WaterTier.accurate
    public let isReversible = true
    public let conservedSeries: Int? = 2

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "hos_eta",
                latex: #"\partial_t\eta"#,
                name: "Surface height",
                role: "The surface moves with the water",
                explanation: #"The first equation says a particle on the surface stays on it. With the second it is the whole of potential flow under a free surface, written on the surface alone (Zakharov, 1968)."#,
                analogy: #"No grid reaches down into the water: the depth is solved exactly, wave by wave."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "hos_W",
                latex: #"-\,(1+|\nabla\eta|^2)\,W"#,
                name: "Vertical velocity at the surface",
                role: "Found from the potential, order by order",
                explanation: #"On flat water $W=|\nabla|\tanh(h|\nabla|)\,\phi$, and that alone gives the FFT ocean. Under a real surface $W$ is expanded in powers of $\eta$; three orders are kept, enough for waves to trade energy four at a time."#,
                analogy: #"Each order costs two more transforms, which is why this is called the high-order spectral method."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "hos_advect",
                latex: #"+\,\nabla\phi\cdot\nabla\eta"#,
                name: "Advection",
                role: "The flow carries the surface sideways",
                explanation: #"Water moving along a slope raises or lowers the surface at a fixed point. Short waves riding on a long one are carried by its flow this way."#,
                analogy: #"It is why the crests of a steep wave lean forward."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "hos_phi",
                latex: #"=\,\partial_t\phi"#,
                name: "Surface potential",
                role: "Its slope is the flow along the surface",
                explanation: #"$\phi$ is the velocity potential evaluated on the moving surface. The second equation is Bernoulli's law there, where the pressure is that of the air."#,
                analogy: #"$\eta$ and $\phi$ are position and momentum: the pair $\eta+i\,(\omega/g)\,\phi$ is the FFT ocean's complex surface."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "hos_gravity",
                latex: #"+\,g\,\eta"#,
                name: "Gravity",
                role: "Pulls raised water back down",
                explanation: #"The restoring force. With the flat-water part of $W$ it gives every small wave its frequency, $\omega^2=gk\tanh(kh)$."#,
                analogy: #"The spring of the oscillator; $W$ is its inertia."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "hos_bernoulli",
                latex: #"+\,\tfrac12|\nabla\phi|^2-\tfrac12(1+|\nabla\eta|^2)\,W^2"#,
                name: "Dynamic pressure",
                role: "Fast water changes the potential",
                explanation: #"The kinetic energy of the water at the surface. With the advection term it makes a steep wave travel faster than a small one, $c=\sqrt{g/k}\,(1+\tfrac12(ka)^2)$, and makes a uniform wave train unstable."#,
                analogy: #"Averaged over the fast crests it becomes the $|\psi|^2\psi$ term of the cubic equation on the Simulation page."#,
                highlight: .dispersionKinetic
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "hos_H",
                latex: "H",
                name: "Total energy",
                role: "Conserved: the equations are Hamiltonian",
                explanation: #"Per unit area and density, $H=\tfrac12\,\overline{g\,\eta^2+\phi\,\partial_t\eta}$. The truncated equations are exactly the equations of motion of this $H$, so it holds to the accuracy of the time step."#,
                analogy: #"It falls only when a steep crest sends energy to the top of the band, where the filter removes it as a whitecap would."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "hos_Epot",
                latex: #"\tfrac{1}{2}\,g\,\overline{\eta^2}"#,
                name: "Potential energy",
                role: "Water lifted above the mean level",
                explanation: #"Measured from the surface itself, as for the FFT ocean. Travelling waves hold half their energy here."#,
                analogy: #"When a rogue wave rises it borrows from the motion."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "hos_Ekin",
                latex: #"+\,\tfrac{1}{2}\,\overline{\phi\,\partial_t\eta}"#,
                name: "Kinetic energy",
                role: "Motion of the water below",
                explanation: #"The energy of the whole flow under the surface, written on the surface: the potential times the rate at which water crosses it."#,
                analogy: #"For small waves it is $\tfrac12\,\overline{\phi\,|\nabla|\,\phi}$, the ocean's kinetic energy."#,
                highlight: .dispersionKinetic
            )
        ]
    }

    public var spectrum: [EquationToken] {
        LinearOceanMethod().spectrum
    }

    public var parameters: [ParameterDescriptor] {
        // The sea is described by the FFT ocean's own parameters, so the two start alike.
        let sea = ["wind", "direction", "spread", "gamma", "depth"]
        return LinearOceanMethod().parameters.filter { sea.contains($0.id) } + [
            ParameterDescriptor(id: "height", latex: "a/a_0", label: "Wave height (× the scenario's)", range: 0.05...2, step: 0.05, defaultValue: 1,
                                requiresReset: true, role: .focusing,
                                help: "Scales the starting waves. At 1 a sea starts as the FFT ocean's does; small waves behave as the ocean's do, tall ones break."),
            ParameterDescriptor(id: "ripple", latex: #"\delta"#, label: "Ripple in the wave train", range: 0...0.3, step: 0.01, defaultValue: 0.1,
                                requiresReset: true, help: "Size of each sideband of the Benjamin–Feir train, as a share of the wave's height. Without one the train waits for rounding noise."),
            ParameterDescriptor(id: "patch", latex: "L", label: "Patch size (m)", range: 8...1024, step: 8, defaultValue: 256, format: "%.0f",
                                requiresReset: true, help: "Side of the periodic patch of water.")
        ]
    }

    public var presets: [ModelPreset] {
        let ocean = LinearOceanMethod()
        let shared = [WaterScenario.randomSea, .swell, .drop, .waveGroup].map { scenario in
            scenario.preset(ocean.preset(id: scenario.id)!.values.filter { $0.key != "chop" }.merging(["height": 1]) { $1 })
        }
        return shared + [
            WaterScenario.stokesWave.preset(["depth": 200, "height": 1, "patch": 32]),
            WaterScenario.benjaminFeir.preset(["depth": 200, "height": 1, "ripple": 0.15, "patch": 8])
        ]
    }

    public var series: [DiagnosticSeries] {
        [
            DiagnosticSeries(id: "kinetic", latex: #"E_{\mathrm{kin}}"#, name: "Kinetic energy", role: .kinetic, format: "%+.4g"),
            DiagnosticSeries(id: "potential", latex: #"E_{\mathrm{pot}}"#, name: "Potential energy", role: .potential, format: "%+.4g"),
            DiagnosticSeries(id: "total", latex: "H", name: "Energy", role: .total, format: "%+.4g")
        ]
    }

    public func resolutions(dimension: Int) -> [Int] { [128, 256, 512, 1024] }
    public func defaultResolution(dimension: Int) -> Int { 512 }

    public func resolutionNote(_ resolution: Int, dimension: Int, _ p: ParameterValues) -> String? {
        String(format: "Keeps waves down to four cells, %.2f m, and none much shorter than the sea is tall.", 4 * p["patch"] / Double(resolution))
    }

    public func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape {
        LatticeShape(extents: [resolution, resolution], lengths: [Float(p["patch"]), Float(p["patch"])])
    }

    public func frequency(k: Double, _ p: ParameterValues) -> Double? {
        LinearOceanMethod.frequency(k: k, depth: p["depth"])
    }

    public func spectrumTarget(k: Double, binWidth: Double, _ p: ParameterValues, scenario: WaterScenario) -> Double? {
        LinearOceanMethod().spectrumTarget(k: k, binWidth: binWidth, p, scenario: scenario).map { $0 * p["height"] }
    }

    public func note(_ p: ParameterValues, scenario: WaterScenario) -> String? {
        guard let train = Self.waveTrain(scenario, p, patch: p["patch"]) else { return LinearOceanMethod().note(p, scenario: scenario) }
        let small = (LinearOceanMethod.gravity / train.wavenumber).squareRoot()
        if scenario == .stokesWave {
            return String(format: #"Steepness $ka$ = %.2f. Crests run at $c=\sqrt{g/k}\,(1+\tfrac12(ka)^2)$ = %.2f m/s; a small wave of this length at %.2f"#,
                          train.steepness, Self.stokesSpeed(wavenumber: train.wavenumber, steepness: train.steepness), small)
        }
        let rate = Self.sidebandGrowthRate(wavenumber: train.wavenumber, steepness: train.steepness, sideband: Double(train.sideband) / Double(train.waves))
        guard rate > 0 else { return String(format: #"Steepness $ka$ = %.2f. This ripple is too short to grow"#, train.steepness) }
        return String(format: #"Steepness $ka$ = %.2f, period %.1f s. The ripple grows by $e$ every %.0f s"#,
                      train.steepness, 2 * Double.pi / (train.wavenumber * small), 1 / rate)
    }

    public func makeSolver(context: GPUContext) throws -> any WaterSolver {
        try HOSWavesSolver(context: context)
    }

    // MARK: - Formulas shared with the solver

    /// The filter's rate at the top of the kept band, in units of the
    /// frequency of the wave there.
    static let filterRate = 1.0

    /// The slope at which the run stops: a face of 60°. No steady wave is
    /// steeper than 0.59 (Stokes' 30° crest). Between the two a crest is
    /// spilling and the filter stands in for the whitecap; past 60° it is
    /// turning over.
    static let breakingSlope = 1.73

    /// The state keeps no wave whose wavenumber times the significant
    /// amplitude of the starting sea, half its significant height, exceeds
    /// this. Measured on the wind sea and the swell at 512² and 1024²: with 3
    /// both ran five minutes with slopes below 1.2; with no limit the 1024²
    /// runs broke within seconds.
    static let heightLimit = 3.0

    /// The largest wavenumber the dealiasing rule keeps: a quarter of the lattice along an axis.
    static func topWavenumber(_ shape: LatticeShape) -> Double {
        (0..<shape.rank).map { Double(shape.extents[$0] / 4) * Double(shape.dk(axis: $0)) }.max()!
    }

    /// A regular wave travelling along x, with a sideband on each side of it
    /// when `ripple` is not zero.
    struct WaveTrain {
        /// Crests across the patch.
        let waves: Int
        let wavenumber: Double
        /// k a, with a the height of the first harmonic.
        let steepness: Double
        /// Modes between the wave and each sideband.
        let sideband: Int
        /// Height of each sideband over that of the wave.
        let ripple: Double

        var amplitude: Double { steepness / wavenumber }

        /// Stokes' wave in deep water to third order, as the harmonics of
        /// η = Σ height·cos nθ and φ = Σ potential·sin nθ on the surface:
        /// η = a (cos θ + ½ε cos 2θ + ⅜ε² cos 3θ) and
        /// φ = a √(g/k) ((1 − ¼ε²) sin θ + ½ε sin 2θ + ⅜ε² sin 3θ), ε = ka.
        var harmonics: [(height: Double, potential: Double)] {
            let e = steepness
            let flow = amplitude * (LinearOceanMethod.gravity / wavenumber).squareRoot()
            return [(amplitude, flow * (1 - 0.25 * e * e)), (0.5 * e * amplitude, 0.5 * e * flow), (0.375 * e * e * amplitude, 0.375 * e * e * flow)]
        }
    }

    /// The wave train a scenario starts from, or nil for a scenario that
    /// starts from one of the ocean's states.
    static func waveTrain(_ scenario: WaterScenario, _ p: ParameterValues, patch: Double) -> WaveTrain? {
        let dk = 2 * Double.pi / patch
        switch scenario {
        case .stokesWave: return WaveTrain(waves: 8, wavenumber: 8 * dk, steepness: 0.2 * p["height"], sideband: 0, ripple: 0)
        case .benjaminFeir: return WaveTrain(waves: 5, wavenumber: 5 * dk, steepness: 0.1 * p["height"], sideband: 1, ripple: p["ripple"])
        default: return nil
        }
    }

    /// Phase speed of a Stokes wave in deep water, to third order in its steepness.
    static func stokesSpeed(wavenumber k: Double, steepness: Double) -> Double {
        (LinearOceanMethod.gravity / k).squareRoot() * (1 + 0.5 * steepness * steepness)
    }

    /// Growth rate of a sideband pair at k (1 ± κ) on a deep-water wave train
    /// of steepness ε: (ω/8) κ √(8ε²(1 − κ) − κ² − 4ε⁴), zero where the pair
    /// is stable. This is the linear stability of the uniform train in
    /// Dysthe's equation (1979); without the terms that equation adds to the
    /// cubic Schrödinger equation it is Benjamin and Feir's (1967) result,
    /// (ω/8) κ √(8ε² − κ²).
    static func sidebandGrowthRate(wavenumber k: Double, steepness e: Double, sideband kappa: Double) -> Double {
        let omega = (LinearOceanMethod.gravity * k).squareRoot()
        return omega / 8 * kappa * max(8 * e * e * (1 - kappa) - kappa * kappa - 4 * e * e * e * e, 0).squareRoot()
    }
}
