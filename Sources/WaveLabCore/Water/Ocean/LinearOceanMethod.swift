import Foundation

/// The FFT ocean of games and film (Tessendorf, 2001): a sum of linear waves,
/// each turning at its own frequency.
///
///     i ζ_t = ω(|∇|) ζ,    η = Re ζ,    ω² = g k tanh(k h)
///
/// The waves do not interact, so the state is one complex amplitude per
/// wavevector and a step of any length is exact. A wind sea starts from a
/// JONSWAP spectrum with random phases.
public struct LinearOceanMethod: WaterMethod {
    public static let gravity = 9.81

    public let id = "linear_ocean"
    public let name = "FFT Ocean (linear wave spectrum)"
    public let shortName = "FFT Ocean"
    public let tagline = "A sum of independent waves, each turning at its own frequency"
    public let supportedDimensions = [2]
    public let tier = WaterTier.game
    public let isReversible = true
    public let conservedSeries: Int? = 2

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "ocean_dt",
                latex: #"i\,\partial_t\zeta"#,
                name: "Complex surface",
                role: "The height is its real part",
                explanation: #"The surface height is $\eta=\mathrm{Re}\,\zeta$. Writing it as a complex field makes the equation first order in time, like the wave models on the Simulation page."#,
                analogy: #"$|\zeta|$ is the envelope of a wave group; the crests move inside it."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "ocean_omega",
                latex: #"-\,\omega(|\nabla|)\,\zeta"#,
                name: "Dispersion",
                role: "Each wave turns at its own rate",
                explanation: #"In Fourier space this is multiplication by $\omega(k)$, so every amplitude just rotates: $A_k(t)=A_k(0)\,e^{-i\omega t}$. Nothing couples one wave to another."#,
                analogy: #"That is why a game can afford it: one phase rotation per wave and two transforms to draw."#,
                highlight: .dispersionKinetic
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "ocean_E",
                latex: "E",
                name: "Wave energy",
                role: "Constant: waves do not interact",
                explanation: #"Per unit area and density, $E=\tfrac12 g\sum_k|A_k|^2$. A rotation changes no amplitude, so it holds to rounding."#,
                analogy: #"The same number sets the significant wave height, $H_s=4\sqrt{\overline{\eta^2}}$."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "ocean_Epot",
                latex: #"\tfrac{1}{2}\,g\,\overline{\eta^2}"#,
                name: "Potential energy",
                role: "Water lifted above the mean level",
                explanation: #"Measured from the surface itself. For a bump released from rest it starts as all of $E$ and falls to half as the rings spread."#,
                analogy: #"Travelling waves hold half their energy here and half in motion."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "ocean_Ekin",
                latex: #"+\,E_{\mathrm{kin}}"#,
                name: "Kinetic energy",
                role: "Motion of the water below",
                explanation: #"The orbital motion under the waves, found as $E$ less the potential part."#,
                analogy: #"Each particle circles once per wave period."#,
                highlight: .dispersionKinetic
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "ocean_disp",
                latex: #"\omega^2 = g\,k\,\tanh(kh)"#,
                name: "Water-wave dispersion",
                role: "Long waves travel faster",
                explanation: #"In deep water $\omega=\sqrt{gk}$: phase speed $\sqrt{g/k}$ and group speed half of that. Once $kh\lesssim 1$ the bed is felt and every long wave moves at $\sqrt{gh}$."#,
                analogy: #"Lower the depth and watch the rings of a drop stop spreading apart."#,
                highlight: .dispersionSpectrum
            ),
            EquationToken(
                id: "ocean_jonswap",
                latex: #"S(\omega)=\frac{\alpha g^2}{\omega^5}\,e^{-\frac54(\omega_p/\omega)^4}\,\gamma^{\,r}"#,
                name: "Wind-sea spectrum",
                role: "How much energy each frequency carries",
                explanation: #"The JONSWAP form: a peak at $\omega_p=0.855\,g/U$ set by the wind speed $U$, a steep fall below it and an $\omega^{-5}$ tail above. $\gamma=1$ is a fully developed sea."#,
                analogy: #"The line on the spectrum chart; the bars are what the lattice holds."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "wind", latex: "U", label: "Wind speed (m/s)", range: 3...22, step: 0.5, defaultValue: 9, format: "%.1f",
                                requiresReset: true, role: .seedWavenumber, help: "Sets the peak wavelength and the height of a wind sea."),
            ParameterDescriptor(id: "direction", latex: #"\theta"#, label: "Direction (degrees)", range: -180...180, step: 5, defaultValue: 25, format: "%.0f",
                                requiresReset: true, help: "Where the wind blows to, and where a wave group travels."),
            ParameterDescriptor(id: "spread", latex: "s", label: "Directional focus", range: 1...40, step: 1, defaultValue: 6, format: "%.0f",
                                requiresReset: true, help: "Exponent of the spreading function. Large values line the crests up."),
            ParameterDescriptor(id: "gamma", latex: #"\gamma"#, label: "Peak sharpness", range: 1...7, step: 0.1, defaultValue: 3.3, format: "%.1f",
                                requiresReset: true, help: "1 is a fully developed sea; larger values gather the energy at the peak."),
            ParameterDescriptor(id: "depth", latex: "h", label: "Depth (m)", range: 1...200, step: 1, defaultValue: 200, format: "%.0f",
                                role: .confinement, help: "Still-water depth. Shallow water slows the long waves."),
            ParameterDescriptor(id: "chop", latex: #"\lambda"#, label: "Choppiness", range: 0...1.4, step: 0.05, defaultValue: 1.0,
                                help: "How far the surface is shifted sideways along the particle orbits. 1 is the physical amount; it sharpens the crests."),
            ParameterDescriptor(id: "patch", latex: "L", label: "Patch size (m)", range: 64...1024, step: 64, defaultValue: 256, format: "%.0f",
                                requiresReset: true, help: "Side of the periodic patch of sea.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            WaterScenario.randomSea.preset(["wind": 9, "direction": 25, "spread": 6, "gamma": 3.3, "depth": 200, "chop": 1.0, "patch": 256]),
            WaterScenario.swell.preset(["wind": 12, "direction": 10, "spread": 40, "gamma": 7, "depth": 200, "chop": 1.0, "patch": 512]),
            WaterScenario.drop.preset(["depth": 200, "chop": 1.0, "patch": 256]),
            WaterScenario.waveGroup.preset(["direction": 0, "depth": 200, "chop": 1.0, "patch": 256])
        ]
    }

    public var series: [DiagnosticSeries] {
        [
            DiagnosticSeries(id: "kinetic", latex: #"E_{\mathrm{kin}}"#, name: "Kinetic energy", role: .kinetic),
            DiagnosticSeries(id: "potential", latex: #"E_{\mathrm{pot}}"#, name: "Potential energy", role: .potential),
            DiagnosticSeries(id: "total", latex: "E", name: "Wave energy", role: .total)
        ]
    }

    public func resolutions(dimension: Int) -> [Int] { [128, 256, 512, 1024] }
    public func defaultResolution(dimension: Int) -> Int { 512 }

    public func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape {
        LatticeShape(extents: [resolution, resolution], lengths: [Float(p["patch"]), Float(p["patch"])])
    }

    public func frequency(k: Double, _ p: ParameterValues) -> Double? {
        Self.frequency(k: k, depth: p["depth"])
    }

    public func spectrumTarget(k: Double, binWidth: Double, _ p: ParameterValues, scenario: WaterScenario) -> Double? {
        guard scenario == .randomSea || scenario == .swell, k > 0 else { return nil }
        return (2 * Self.wavenumberSpectrum(k: k, wind: p["wind"], gamma: p["gamma"]) * binWidth).squareRoot()
    }

    public func note(_ p: ParameterValues, scenario: WaterScenario) -> String? {
        switch scenario {
        case .randomSea, .swell:
            let k = Self.peakWavenumber(wind: p["wind"])
            let omega = Self.frequency(k: k, depth: p["depth"])
            return String(format: #"Peak wavelength $\lambda_p$ = %.0f m, period $T_p$ = %.1f s"#, 2 * Double.pi / k, 2 * Double.pi / omega)
        case .drop:
            return String(format: #"Long waves lead: $c=\sqrt{g/k}$ in deep water, capped at $\sqrt{gh}$ = %.1f m/s"#, (Self.gravity * p["depth"]).squareRoot())
        case .waveGroup:
            let k = Self.groupWavenumber(patch: p["patch"])
            return String(format: #"Crests move at $c$ = %.1f m/s, the group at $c_g=\tfrac12 c$ = %.1f m/s"#,
                          (Self.gravity / k).squareRoot(), 0.5 * (Self.gravity / k).squareRoot())
        case .damBreak, .beach, .cylinder:
            return nil
        }
    }

    public func makeSolver(context: GPUContext) throws -> any WaterSolver {
        try LinearOceanSolver(context: context)
    }

    // MARK: - Formulas shared with the solver

    static func frequency(k: Double, depth: Double) -> Double {
        (gravity * k * tanh(min(k * depth, 20))).squareRoot()
    }

    static func peakWavenumber(wind: Double) -> Double {
        let peak = 0.855 * gravity / wind
        return peak * peak / gravity
    }

    /// Carrier wavenumber of the wave group: twenty wavelengths across the patch.
    static func groupWavenumber(patch: Double) -> Double { 2 * Double.pi * 20 / patch }

    /// The JONSWAP spectrum as a density in wavenumber, all directions summed.
    static func wavenumberSpectrum(k: Double, wind: Double, gamma: Double) -> Double {
        let omega = (gravity * k).squareRoot()
        let peak = 0.855 * gravity / wind
        let sigma = omega <= peak ? 0.07 : 0.09
        let offset = (omega - peak) / (sigma * peak)
        let frequencySpectrum = 0.0081 * gravity * gravity / pow(omega, 5) * exp(-1.25 * pow(peak / omega, 4)) * pow(gamma, exp(-0.5 * offset * offset))
        return frequencySpectrum * gravity / (2 * omega)
    }

    /// Makes cos^2s(θ/2) integrate to one over the circle.
    static func spreadingNorm(_ s: Double) -> Double {
        exp(lgamma(s + 1) - lgamma(s + 0.5)) / (2 * Double.pi.squareRoot())
    }
}
