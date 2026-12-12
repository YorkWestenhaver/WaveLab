import Foundation

/// Nonlinear Schrödinger field in a confining cavity or an expanding box.
///
/// In comoving coordinates x (physical position r = a x) and with the field
/// rescaled as χ = a^{d/2} ψ so that ∫|χ|² dx is conserved, the equation is
///
///     i χ_t + a⁻² ∇²χ + g a⁻ᵈ |χ|²χ + g₅ a⁻²ᵈ |χ|⁴χ − ½ Ω² a² x² χ = 0,   a(t) = e^{Ht}.
///
/// Every coefficient is a power of a(t), so the split step stays exact per
/// stage: each stage uses the closed-form time integral of its coefficient.
/// With H = 0 this is the trapped quintic NLS.
public struct CosmologicalNLSModel: WaveModel {
    public enum Seed: UInt32 {
        case packet = 0   // two overlapping Gaussian packets
        case sea = 1      // background with a ripple (1D) or isotropic noise
    }

    public let id = "cosmo_nls"
    public let name = "Cosmological NLS (cavity vs expansion)"
    public let shortName = "AdS / dS"
    public let tagline = "A confining cavity, an expanding box, and collapse that does not come back"
    public let supportedDimensions = [1, 2, 3]

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "cosmo_idt",
                latex: #"i\,\partial_t\chi"#,
                name: "Comoving field",
                role: "Conserves comoving mass",
                explanation: #"$\chi = a^{d/2}\psi$ is the field in coordinates that expand with the box, so $\int|\chi|^2$ is conserved. The physical field $\psi$ is diluted by $a^{-d/2}$ as the box grows."#,
                analogy: #"Evolution stays unitary. Expansion appears only as time-dependent coefficients."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "cosmo_lap",
                latex: #"+\,a^{-2}\nabla^2\chi"#,
                name: "Redshifted dispersion",
                role: "Wavelengths stretch",
                explanation: #"A ripple with comoving wavenumber $k$ has physical wavenumber $k/a$. As $a$ grows its wavelength stretches and its dispersion switches off as $a^{-2}$."#,
                analogy: #"Cosmological redshift: modes freeze once the expansion outruns their oscillation."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "cosmo_cubic",
                latex: #"+\,g\,a^{-d}|\chi|^2\chi"#,
                name: "Diluted focusing",
                role: "Self-attraction fades",
                explanation: #"The physical density falls as $a^{-d}$, so focusing weakens as the box grows. The peak growth rate is $gA^2a^{-d}$, and its time integral is finite: at most $gA^2/(dH)$ e-folds of growth are ever available."#,
                analogy: #"Clumping races the expansion. If the expansion is fast enough, perturbations freeze before they can collapse."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "cosmo_quintic",
                latex: #"+\,g_5\,a^{-2d}|\chi|^4\chi"#,
                name: "Quintic focusing",
                role: "Breaks integrability",
                explanation: #"In one dimension the cubic equation is integrable and a peak always comes back. Adding $g_5>0$ breaks that: past a threshold the peak keeps narrowing and does not return."#,
                analogy: #"The difference between a breather that returns and collapse behind a horizon."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "cosmo_trap",
                latex: #"-\,\frac{1}{2}\Omega^2 a^2 x^2\chi"#,
                name: "Confining cavity",
                role: "Reflecting boundary",
                explanation: #"A harmonic well. Its levels are evenly spaced, $\omega_n = \sqrt{2}\,\Omega\,(n+\frac{1}{2})$ per dimension, so waves return to the centre in step and refocus again and again."#,
                analogy: #"Anti-de Sitter space also has an evenly spaced spectrum, which is what drives its resonant turbulence."#,
                highlight: .trapOrExpansion
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "cosmo_H",
                latex: #"H(t)"#,
                name: "Comoving energy",
                role: "Conserved only when H = 0",
                explanation: #"With no expansion the energy is conserved exactly. With $a(t)$ growing the Hamiltonian depends on time and its value drifts: the expansion does work on the field."#,
                analogy: #"A static cavity has a conserved energy. An expanding universe has no global one."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "cosmo_Ekin",
                latex: #"\int a^{-2}|\nabla\chi|^2 + \frac{1}{2}\Omega^2a^2x^2|\chi|^2"#,
                name: "Gradient and cavity energy",
                role: "Positive",
                explanation: #"Gradient energy, redshifted by $a^{-2}$, plus the energy of sitting away from the centre of the well."#,
                analogy: #"The part of the energy that resists concentration."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "cosmo_Epot",
                latex: #"-\int \frac{g}{2a^{d}}|\chi|^4 + \frac{g_5}{3a^{2d}}|\chi|^6"#,
                name: "Interaction energy",
                role: "Unbounded below when g₅ > 0",
                explanation: #"With $g_5>0$ the $|\chi|^6$ term falls faster than gradient energy can rise, so there is no lowest-energy peak to settle into."#,
                analogy: #"Past the threshold nothing stops the collapse."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "cosmo_disp",
                latex: #"\omega^2 = \frac{k^2}{a^2}\left(\frac{k^2}{a^2} - \frac{2g_{\mathrm{eff}}A^2}{a^{d}}\right)"#,
                name: "Dispersion in an expanding box",
                role: "The unstable band moves",
                explanation: #"For comoving $k$ the unstable band ends at $k_c \propto a^{1-d/2}$: it widens in one dimension, holds in two and closes in three, while the growth rate falls as $a^{-d}$ in all of them."#,
                analogy: #"The balance between clumping and expansion, one wavenumber at a time."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "g", latex: "g", label: "Cubic focusing", range: -2.0...3.0, step: 0.05, defaultValue: 2.0,
                                format: "%+.2f", role: .focusing, help: "Strength of the cubic self-attraction."),
            ParameterDescriptor(id: "g5", latex: "g_5", label: "Quintic focusing", range: -0.2...0.6, step: 0.02, defaultValue: 0.0,
                                format: "%+.2f", role: .collapse, help: "Above zero, peaks past a threshold collapse and do not return."),
            ParameterDescriptor(id: "omega", latex: #"\Omega"#, label: "Cavity confinement", range: 0.0...1.2, step: 0.05, defaultValue: 0.45,
                                role: .confinement, help: "Strength of the harmonic well."),
            ParameterDescriptor(id: "hubble", latex: "H", label: "Hubble rate", range: 0.0...2.0, step: 0.02, defaultValue: 0.0,
                                role: .expansion, help: "Expansion rate of the box: a(t) = exp(H t)."),
            ParameterDescriptor(id: "A", latex: "A", label: "Amplitude", range: 0.4...2.2, step: 0.05, defaultValue: 1.25,
                                requiresReset: true, help: "Initial height of the packet or background.")
        ]
    }

    public var presets: [ModelPreset] {
        [
            ModelPreset(id: "ads_cavity", name: "Confining Cavity",
                        summary: "Waves reflect inside a harmonic well and refocus repeatedly while the energy stays fixed.",
                        values: ["g": 2.0, "g5": 0.0, "omega": 0.45, "hubble": 0.0, "A": 1.35], seed: Seed.packet.rawValue),
            ModelPreset(id: "ds_hubble", name: "Hubble Stretch",
                        summary: "The box expands as a = exp(H t). Peaks form while focusing still outpaces dilution, then stretch apart and freeze.",
                        values: ["g": 2.0, "g5": 0.0, "omega": 0.0, "hubble": 0.12, "A": 1.25], seed: Seed.sea.rawValue),
            ModelPreset(id: "ds_frozen", name: "Expansion Wins",
                        summary: "The same sea with H = 2. Fewer e-folds of growth are available than the ripple needs, so nothing forms.",
                        values: ["g": 2.0, "g5": 0.0, "omega": 0.0, "hubble": 2.0, "A": 1.25], seed: Seed.sea.rawValue),
            ModelPreset(id: "bh_collapse", name: "Irreversible Collapse",
                        summary: "Quintic focusing breaks integrability: the peak narrows until it hits the collapse guard.",
                        values: ["g": 1.8, "g5": 0.42, "omega": 0.30, "hubble": 0.0, "A": 1.55], seed: Seed.packet.rawValue)
        ]
    }

    public let metalSource = #"""
    static inline float wl_linear_phase(float k2, constant float* c) {
        return c[0] * k2;
    }

    static inline float wl_nonlinear(float rho, float r2, float aux, constant float* c) {
        return (c[1] + c[2] * rho) * rho - c[3] * r2;
    }

    static inline float wl_potential_density(float rho, float r2, float aux, constant float* c) {
        return (c[3] * r2 - (0.5f * c[1] + (1.0f / 3.0f) * c[2] * rho) * rho) * rho;
    }

    static inline float wl_seed_spectrum(float k2, uint kind, constant float* s) {
        return exp(-0.5f * k2 / (s[3] * s[3]));
    }

    static inline float2 wl_seed_field(float4 x, float2 noise, uint kind, constant float* s, constant WLLattice& L) {
        const float A = s[0];
        if (kind == 1u) {
            if (L.rank == 1u) {
                const float dk = 2.0f * M_PI_F / L.length[0];
                const float ripple = cos(max(1.0f, round(s[1] / dk)) * dk * x.x);
                return A * float2(1.0f + s[2] * ripple, 0.3f * s[2] * ripple);
            }
            return A * float2(1.0f + s[2] * noise.x, 0.3f * s[2] * noise.y);
        }
        // Two packets, the second off centre so their modes mix.
        const float w = 0.15f * L.length[0];
        const float shift = 0.16f * L.length[0];
        const float r2 = dot(x, x);
        const float r2Off = r2 - x.x * x.x + (x.x - shift) * (x.x - shift);
        const float e1 = A * exp(-0.5f * r2 / (w * w));
        const float e2 = 0.55f * A * exp(-0.5f * r2Off / (0.65f * w * w));
        return float2(e1 + e2, 0.25f * e2);
    }
    """#

    public func scaleFactor(_ p: ParameterValues) -> ScaleFactor {
        p["hubble"] == 0 ? .flat : .deSitter(hubble: p["hubble"])
    }

    public func coefficients(_ p: ParameterValues, dimension: Int, weight: ScaleWeight) -> [Float] {
        let d = Double(dimension)
        return [
            Float(weight(-2)),
            Float(p["g"] * weight(-d)),
            Float(p["g5"] * weight(-2 * d)),
            Float(0.5 * p["omega"] * p["omega"] * weight(2))
        ]
    }

    public func seedParameters(_ p: ParameterValues, shape: LatticeShape, seed: UInt32) -> [Float] {
        let band = max(0.75 * criticalWavenumber(p, dimension: shape.rank, time: 0), 2 * Double(shape.dk(axis: 0)))
        return [Float(p["A"]), 1.25, 0.16, Float(band)]
    }

    public func seedUsesNoise(_ seed: UInt32, dimension: Int) -> Bool {
        seed == Seed.sea.rawValue && dimension > 1
    }

    public func linearFrequency(k2: Double, _ p: ParameterValues, dimension: Int, time: Double) -> Double {
        let a = scaleFactor(p).a(time)
        return k2 / (a * a)
    }

    /// Focusing strength per unit density at time t, in comoving variables.
    private func response(_ p: ParameterValues, dimension: Int, a: Double) -> Double {
        let d = Double(dimension)
        let rho = p["A"] * p["A"]
        return -p["g"] * pow(a, -d) - 2 * p["g5"] * rho * pow(a, -2 * d)
    }

    public func dispersion(k: Double, _ p: ParameterValues, dimension: Int, time: Double) -> DispersionPoint {
        let a = scaleFactor(p).a(time)
        return .bogoliubov(k: k, b: 1 / (a * a), density: p["A"] * p["A"], response: response(p, dimension: dimension, a: a))
    }

    public func criticalWavenumber(_ p: ParameterValues, dimension: Int, time: Double) -> Double {
        let a = scaleFactor(p).a(time)
        let r = response(p, dimension: dimension, a: a)
        return r < 0 ? p["A"] * a * (-2 * r).squareRoot() : 0
    }

    public func referenceAmplitude(_ p: ParameterValues) -> Double { p["A"] }
    public func trapStrength(_ p: ParameterValues) -> Double { p["omega"] * p["omega"] }

    public func note(_ p: ParameterValues, dimension: Int, time: Double) -> String? {
        let budget = growthBudget(p, dimension: dimension)
        guard budget.isFinite, budget > 0 else { return nil }
        return String(format: #"Growth budget $gA^2/(dH)$ = %.1f e-folds. A ripple of depth $\varepsilon$ needs about $\ln(1/\varepsilon)$ to become a peak."#, budget)
    }

    /// Upper bound on the e-folds of modulational growth an expanding box
    /// allows: the time integral of the peak growth rate g A² a⁻ᵈ.
    public func growthBudget(_ p: ParameterValues, dimension: Int) -> Double {
        let h = p["hubble"]
        let rate = p["g"] * p["A"] * p["A"]
        guard rate > 0 else { return 0 }
        return h > 0 ? rate / (Double(dimension) * h) : .infinity
    }
}
