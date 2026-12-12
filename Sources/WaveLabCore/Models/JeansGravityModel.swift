import Foundation

/// Self-gravitating Schrödinger–Poisson fluid (the fuzzy dark matter system),
/// static or in a matter-dominated expanding box.
///
///     i χ_t + ½ a⁻² ∇²χ − a^{2−d} G Φ χ − (c_s²/ρ₀) a⁻ᵈ (|χ|² − ρ₀) χ = 0
///     ∇²Φ = 4π (|χ|² − ρ₀)
///
/// χ is the comoving field and a(t) = (1 + 3Ht/2)^{2/3}. The Poisson equation
/// is solved in k-space inside the same fused FFT pass that the linear step
/// uses, once per nonlinear stage.
public struct JeansGravityModel: WaveModel {
    public enum Seed: UInt32 {
        case mode = 0   // one lattice mode per axis
        case web = 1    // isotropic random field
    }

    public let id = "jeans_gravity"
    public let name = "Jeans Collapse (Schrödinger–Poisson)"
    public let shortName = "Jeans Gravity"
    public let tagline = "Gravity against pressure, and what expansion does to the outcome"
    public let supportedDimensions = [1, 2, 3, 4]
    public let usesAuxField = true

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "jeans_idt",
                latex: #"i\,\partial_t\chi + \frac{1}{2a^2}\nabla^2\chi"#,
                name: "Quantum fluid",
                role: "Density is |χ|²",
                explanation: #"A fluid of density $\rho=|\chi|^2$ written as one complex field. The gradient term acts as a pressure at short wavelengths, so the density never forms shocks."#,
                analogy: #"The Schrödinger–Poisson system used for ultralight dark matter."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "jeans_phi",
                latex: #"-\,a^{2-d}\,G\,\Phi\,\chi"#,
                name: "Newtonian gravity",
                role: "Long-range attraction",
                explanation: #"$\Phi$ solves $\nabla^2\Phi = 4\pi(\rho-\rho_0)$, recomputed on the GPU at every stage. Dense regions dig a well and pull their surroundings in."#,
                analogy: #"A $1/k^2$ attraction: the longer the wavelength, the stronger the pull."#,
                highlight: .gravityPotential
            ),
            EquationToken(
                id: "jeans_cs",
                latex: #"-\,\frac{c_s^2}{\rho_0 a^{d}}\,(\rho-\rho_0)\,\chi"#,
                name: "Pressure",
                role: "Resists clumping",
                explanation: #"Ordinary gas pressure pushing dense regions back out. Raise $c_s$ and sound waves win; raise $G$ and gravity wins."#,
                analogy: #"Together with gravity it sets the Jeans scale."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "jeans_H",
                latex: #"H(t)"#,
                name: "Total energy",
                role: "Conserved when static",
                explanation: #"Kinetic and pressure energy plus the negative energy of gravitational binding. Conserved while the box is static; in an expanding box it changes with $a(t)$."#,
                analogy: #"Collapse trades binding energy for motion."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "jeans_Ekin",
                latex: #"\int \frac{1}{2a^2}|\nabla\chi|^2"#,
                name: "Kinetic energy",
                role: "Infall and internal motion",
                explanation: #"Rises as matter accelerates into the collapsing clumps."#,
                analogy: #"Energy gained by falling into the wells."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "jeans_Egrav",
                latex: #"\int \frac{G}{2a^{d-2}}\,\Phi\,\delta\rho + \frac{c_s^2}{2\rho_0a^{d}}\,\delta\rho^2"#,
                name: "Binding and pressure energy",
                role: "Gravity's part is negative",
                explanation: #"The gravitational part is $-2\pi G\sum_k|\delta\rho_k|^2/k^2$, negative for any density contrast $\delta\rho$. Clumping releases it."#,
                analogy: #"The same sign as the focusing term of the cubic equation."#,
                highlight: .gravityPotential
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "jeans_disp",
                latex: #"\omega^2 = \frac{k^4}{4a^4} + \frac{c_s^2k^2}{a^{d+2}} - \frac{4\pi G\rho_0}{a^{d}}"#,
                name: "Jeans dispersion",
                role: "Long waves collapse",
                explanation: #"Below the Jeans wavenumber $k_J$ gravity beats pressure, $\omega^2<0$, and the mode grows. In a static box the growth is exponential; in a matter-dominated one the falling density slows it to a power of time."#,
                analogy: #"The same imaginary-frequency instability as Benjamin–Feir, with gravity as the attraction."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "G", latex: "G", label: "Gravity", range: 0.0...0.6, step: 0.02, defaultValue: 0.22,
                                role: .collapse, help: "Newton's constant. Larger values widen the unstable band."),
            ParameterDescriptor(id: "cs", latex: "c_s", label: "Sound speed", range: 0.0...3.0, step: 0.05, defaultValue: 0.85,
                                help: "Pressure. Raise it to stabilise the fluid into sound waves."),
            ParameterDescriptor(id: "hubble", latex: "H", label: "Hubble rate", range: 0.0...1.0, step: 0.02, defaultValue: 0.0,
                                role: .expansion, help: "Initial expansion rate of a matter-dominated box. Zero is static."),
            ParameterDescriptor(id: "A", latex: #"\sqrt{\rho_0}"#, label: "Mean amplitude", range: 0.4...1.6, step: 0.05, defaultValue: 1.0,
                                requiresReset: true, help: "Square root of the mean density."),
            ParameterDescriptor(id: "kMode", latex: "k", label: "Seed wavenumber", range: 0.25...2.5, step: 0.25, defaultValue: 0.75,
                                requiresReset: true, role: .seedWavenumber,
                                help: "Below the Jeans wavenumber the seed collapses; above it, it oscillates as sound.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            ModelPreset(id: "jeans_clump", name: "Jeans Clumping",
                        summary: "A long-wavelength ripple below the Jeans wavenumber. Gravity beats pressure and it collapses into bound clumps.",
                        values: ["G": 0.22, "cs": 0.85, "hubble": 0.0, "A": 1.0, "kMode": 0.75], seed: Seed.mode.rawValue),
            ModelPreset(id: "acoustic_stable", name: "Stable Sound",
                        summary: "A higher sound speed puts the same kind of ripple above the Jeans wavenumber. It oscillates as a sound wave.",
                        values: ["G": 0.14, "cs": 2.40, "hubble": 0.0, "A": 1.0, "kMode": 1.00], seed: Seed.mode.rawValue),
            ModelPreset(id: "cosmic_web", name: "Cosmic Web",
                        summary: "Random initial fluctuations, shaped by their own gravity into filaments, nodes and voids.",
                        values: ["G": 0.24, "cs": 0.65, "hubble": 0.0, "A": 1.0, "kMode": 0.75], seed: Seed.web.rawValue),
            ModelPreset(id: "expanding_web", name: "Expanding Universe",
                        summary: "The cosmic web in a matter-dominated expanding box. Structure still forms, but as a power of time.",
                        values: ["G": 0.24, "cs": 0.65, "hubble": 0.10, "A": 1.0, "kMode": 0.75], seed: Seed.web.rawValue)
        ]
    }

    public let metalSource = #"""
    #define WL_USES_AUX 1

    static inline float wl_linear_phase(float k2, constant float* c) {
        return c[0] * k2;
    }

    // aux is the potential of unit G: the solution of ∇²Φ = 4π(ρ − ρ₀).
    static inline float wl_aux_source(float rho, constant float* c) {
        return rho - c[3];
    }

    static inline float wl_aux_filter(float k2, constant float* c) {
        return k2 > 0.0f ? -4.0f * M_PI_F / k2 : 0.0f;
    }

    static inline float wl_nonlinear(float rho, float r2, float aux, constant float* c) {
        return -c[1] * aux - c[2] * (rho - c[3]);
    }

    static inline float wl_potential_density(float rho, float r2, float aux, constant float* c) {
        const float contrast = rho - c[3];
        return 0.5f * (c[1] * aux + c[2] * contrast) * contrast;
    }

    static inline float wl_seed_spectrum(float k2, uint kind, constant float* s) {
        return exp(-0.5f * k2 / (s[3] * s[3]));
    }

    static inline float2 wl_seed_field(float4 x, float2 noise, uint kind, constant float* s, constant WLLattice& L) {
        if (kind == 1u) {
            return float2(s[0] * max(1.0f + s[2] * noise.x, 0.1f), 0.0f);
        }
        float sum = 0.0f;
        for (uint d = 0; d < L.rank; ++d) {
            const float dk = 2.0f * M_PI_F / L.length[d];
            sum += cos(max(1.0f, round(s[1] / dk)) * dk * x[d]);
        }
        return float2(s[0] * (1.0f + 0.10f * sum / float(L.rank)), 0.0f);
    }
    """#

    public func scaleFactor(_ p: ParameterValues) -> ScaleFactor {
        .matterDominated(hubble: p["hubble"])
    }

    private func density(_ p: ParameterValues) -> Double { max(p["A"] * p["A"], 1e-4) }

    public func coefficients(_ p: ParameterValues, dimension: Int, weight: ScaleWeight) -> [Float] {
        let d = Double(dimension)
        let rho0 = density(p)
        return [
            Float(0.5 * weight(-2)),
            Float(p["G"] * weight(2 - d)),
            Float(p["cs"] * p["cs"] / rho0 * weight(-d)),
            Float(rho0)
        ]
    }

    public func seedParameters(_ p: ParameterValues, shape: LatticeShape, seed: UInt32) -> [Float] {
        let band = max(0.6 * criticalWavenumber(p, dimension: shape.rank, time: 0), 2 * Double(shape.dk(axis: 0)))
        // 0.2 times the real part of a unit-rms complex field is an amplitude ripple of about 0.14 rms.
        return [Float(p["A"]), Float(p["kMode"]), 0.2, Float(band)]
    }

    public func seedUsesNoise(_ seed: UInt32, dimension: Int) -> Bool { seed == Seed.web.rawValue }

    public func linearFrequency(k2: Double, _ p: ParameterValues, dimension: Int, time: Double) -> Double {
        let a = scaleFactor(p).a(time)
        return 0.5 * k2 / (a * a)
    }

    public func dispersion(k: Double, _ p: ParameterValues, dimension: Int, time: Double) -> DispersionPoint {
        guard k > 1e-9 else { return DispersionPoint(k: 0, omegaSquared: 0) }
        let a = scaleFactor(p).a(time)
        let d = Double(dimension)
        let rho0 = density(p)
        let response = p["cs"] * p["cs"] / rho0 * pow(a, -d) - 4 * .pi * p["G"] * pow(a, 2 - d) / (k * k)
        return .bogoliubov(k: k, b: 0.5 / (a * a), density: rho0, response: response)
    }

    public func criticalWavenumber(_ p: ParameterValues, dimension: Int, time: Double) -> Double {
        // ω² = 0 is a quadratic in q = k²/a²: ¼ q² + c_s² a⁻ᵈ q − 4πGρ₀ a⁻ᵈ = 0.
        let a = scaleFactor(p).a(time)
        let s = pow(a, -Double(dimension))
        let pressure = p["cs"] * p["cs"] * s
        let gravity = 4 * .pi * p["G"] * density(p) * s
        guard gravity > 0 else { return 0 }
        let q = 2 * ((pressure * pressure + gravity).squareRoot() - pressure)
        return a * q.squareRoot()
    }

    public func note(_ p: ParameterValues, dimension: Int, time: Double) -> String? {
        let kJ = criticalWavenumber(p, dimension: dimension, time: time)
        return String(format: #"Jeans wavenumber $k_J$ = %.2f%@"#, kJ, p["hubble"] > 0 ? " (comoving, moving with $a$)." : ".")
    }

    public func referenceAmplitude(_ p: ParameterValues) -> Double { p["A"] }
    public func gradientWeight(_ p: ParameterValues) -> Double { 0.5 }
}
