import Foundation

/// Cubic nonlinear Schrödinger equation in 1 to 4 dimensions.
///
///     i ψ_t + β ∇²ψ + g |ψ|²ψ − g_uv |ψ|⁴ψ = 0
///     H = ∫ β |∇ψ|² − ½ g |ψ|⁴ + ⅓ g_uv |ψ|⁶
public struct CubicNLSModel: WaveModel {
    public enum Seed: UInt32 {
        case modulation = 0   // background plus one lattice mode per axis
        case peregrine = 1
        case solitons = 2
        case noise = 3
    }

    public let id = "cubic_nls"
    public let name = "Focusing Cubic NLS (Benjamin–Feir)"
    public let shortName = "Cubic NLS"
    public let tagline = "Modulational instability, rogue waves and the energy exchange behind them"
    public let supportedDimensions = [1, 2, 3, 4]

    public init() {}

    public var equation: [EquationToken] {
        [
            EquationToken(
                id: "idt",
                latex: #"i\,\partial_t\psi"#,
                name: "Time evolution",
                role: "Rotates the phase",
                explanation: #"Time $t$ is ordinary real time. The factor $i$ makes the complex field $\psi$ turn its phase like a clock hand, so it oscillates where a heat equation would decay."#,
                analogy: #"Unitary Schrödinger evolution. Frequencies on the real axis oscillate; a pair that leaves it to $\pm i\gamma$ grows exponentially."#,
                highlight: .timeEvolution
            ),
            EquationToken(
                id: "laplacian",
                latex: #"+\,\beta\,\nabla^2\psi"#,
                name: "Dispersion",
                role: "Flattens sharp peaks",
                explanation: #"The second spatial derivative measures how sharply the field is curved. On its own it spreads any bump out into ripples."#,
                analogy: #"The kinetic term: it contributes $\beta k^2$ to the frequency and stabilises short wavelengths."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "cubic",
                latex: #"+\,g\,|\psi|^2\psi"#,
                name: "Cubic nonlinearity",
                role: "Self-attraction when focusing",
                explanation: #"Three powers of $\psi$. With $g>0$ (focusing) tall regions pull amplitude inward and steepen. With $g<0$ (defocusing) they push it away and rogue waves cannot form."#,
                analogy: #"Gravity has the focusing sign. Above one dimension focusing can beat dispersion outright and the peak collapses."#,
                highlight: .nonlinearityPotential
            ),
            EquationToken(
                id: "saturation",
                latex: #"-\,g_{\mathrm{uv}}\,|\psi|^4\psi"#,
                name: "Saturation",
                role: "Stops collapse",
                explanation: #"A repulsive quintic term that only matters at large $|\psi|$. Set $g_{\mathrm{uv}}=0$ in two or more dimensions to watch a true finite-time collapse."#,
                analogy: #"A short-distance cutoff: new physics that takes over before the density diverges."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var energy: [EquationToken] {
        [
            EquationToken(
                id: "H_total",
                latex: #"H"#,
                name: "Hamiltonian",
                role: "Conserved total energy",
                explanation: #"$H$ is the energy of the whole field, not its height. A ripple can grow into a peak three times the background while $H$ stays flat, because the two terms move in opposite directions."#,
                analogy: #"The integrator is symplectic and fourth order, so $H$ holds to about $10^{-6}$ over thousands of steps."#,
                highlight: .totalHamiltonian
            ),
            EquationToken(
                id: "E_kin",
                latex: #"\int \beta\,|\nabla\psi|^2"#,
                name: "Gradient energy",
                role: "Cost of steep slopes",
                explanation: #"Never negative. A tall narrow peak has a large slope, so this term rises sharply as a rogue wave forms."#,
                analogy: #"Gradient energy resists localisation."#,
                highlight: .dispersionKinetic
            ),
            EquationToken(
                id: "E_pot",
                latex: #"-\,\frac{g}{2}\int |\psi|^4"#,
                name: "Interaction energy",
                role: "Negative when focusing",
                explanation: #"Gathering amplitude into one peak makes $|\psi|^4$ large, so with $g>0$ this term falls by exactly what the gradient energy gains."#,
                analogy: #"Gravitational potential energy also falls as matter clumps."#,
                highlight: .nonlinearityPotential
            )
        ]
    }

    public var spectrum: [EquationToken] {
        [
            EquationToken(
                id: "disp_rel",
                latex: #"\omega^2 = \beta k^2\left(\beta k^2 - 2gA^2\right)"#,
                name: "Benjamin–Feir dispersion",
                role: "Imaginary frequency means growth",
                explanation: #"Perturb a flat wave of height $A$ with a ripple of wavenumber $k$. Short ripples have $\omega^2>0$ and oscillate. Long ones, $0<k<A\sqrt{2g/\beta}$, have $\omega^2<0$, so $\omega=\pm i\gamma$ and the ripple grows as $e^{\gamma t}$."#,
                analogy: #"Two real frequencies meet at $\omega=0$ and leave along the imaginary axis."#,
                highlight: .dispersionSpectrum
            )
        ]
    }

    public var parameters: [ParameterDescriptor] {
        [
            ParameterDescriptor(id: "g", latex: "g", label: "Nonlinearity", range: -3.0...3.5, step: 0.05, defaultValue: 2.0,
                                format: "%+.2f", role: .focusing,
                                help: "+2 is the textbook focusing case. Below zero the equation is defocusing and stable."),
            ParameterDescriptor(id: "beta", latex: #"\beta"#, label: "Dispersion", range: 0.2...2.5, step: 0.05, defaultValue: 1.0,
                                help: "Larger values spread peaks faster and narrow the unstable band."),
            ParameterDescriptor(id: "A", latex: "A", label: "Background amplitude", range: 0.3...1.6, step: 0.05, defaultValue: 1.0,
                                requiresReset: true,
                                help: "Height of the uniform background. The unstable band widens with A and growth goes as A²."),
            ParameterDescriptor(id: "kMode", latex: "k", label: "Seed wavenumber", range: 0.25...3.0, step: 0.25, defaultValue: 1.25,
                                requiresReset: true, role: .seedWavenumber,
                                help: "Wavenumber of the initial ripple. It grows inside the unstable band and oscillates outside it."),
            ParameterDescriptor(id: "eps", latex: #"\varepsilon"#, label: "Seed depth", range: 0.01...0.40, step: 0.01, defaultValue: 0.08,
                                requiresReset: true,
                                help: "Size of the initial ripple relative to the background."),
            ParameterDescriptor(id: "gSat", latex: #"g_{\mathrm{uv}}"#, label: "Saturation", range: 0.0...0.25, step: 0.01, defaultValue: 0.0,
                                role: .collapse,
                                help: "Repulsive quintic term that prevents finite-time collapse in two or more dimensions.")
        ]
    }

    public var presets: [ModelPreset] {
        let base: [String: Double] = ["g": 2.0, "beta": 1.0, "A": 1.0, "kMode": 1.25, "eps": 0.08, "gSat": 0.0]
        return [
            ModelPreset(id: "akhmediev", name: "Akhmediev Breather",
                        summary: "A flat sea with one small ripple inside the unstable band. It focuses into peaks and returns.",
                        values: base, seed: Seed.modulation.rawValue),
            ModelPreset(id: "peregrine", name: "Peregrine Rogue",
                        summary: "The rational breather: nearly calm, one peak three times the background, then calm again.",
                        values: base, seed: Seed.peregrine.rawValue),
            ModelPreset(id: "solitons", name: "Soliton Collision",
                        summary: "Two bright solitons collide head on and pass through each other unchanged.",
                        values: base, seed: Seed.solitons.rawValue),
            ModelPreset(id: "defocusing", name: "Defocusing",
                        summary: "The same ripple with g = −2. Every wavenumber is stable and nothing grows.",
                        values: base.merging(["g": -2.0, "eps": 0.14]) { $1 }, seed: Seed.modulation.rawValue),
            ModelPreset(id: "noisy_sea", name: "Random Sea",
                        summary: "Small random noise on a calm sea. The instability picks out its own wavelength and throws up peaks.",
                        values: base.merging(["eps": 0.06]) { $1 }, seed: Seed.noise.rawValue)
        ]
    }

    public let metalSource = #"""
    static inline float wl_linear_phase(float k2, constant float* c) {
        return c[0] * k2;
    }

    static inline float wl_nonlinear(float rho, float r2, float aux, constant float* c) {
        return (c[1] + c[2] * rho) * rho;
    }

    static inline float wl_potential_density(float rho, float r2, float aux, constant float* c) {
        return -(0.5f * c[1] + (1.0f / 3.0f) * c[2] * rho) * rho * rho;
    }

    static inline float wl_seed_spectrum(float k2, uint kind, constant float* s) {
        return exp(-0.5f * k2 / (s[5] * s[5]));
    }

    static inline float2 wl_seed_field(float4 x, float2 noise, uint kind, constant float* s, constant WLLattice& L) {
        const float A = s[0];
        const float eps = s[1];
        const float beta = s[3];
        const float g = s[4];
        const float len = L.length[0];
        const float r2 = dot(x, x);

        if (kind == 1u) {
            if (L.rank == 1u) {
                // Peregrine breather shortly before its peak, blended into the
                // background near the periodic boundary.
                const float xs = x.x * sqrt(g / (2.0f * beta));
                const float t0 = -1.05f / max(A * A, 0.25f);
                const float a2 = A * A;
                const float denom = 1.0f + 4.0f * a2 * xs * xs + 16.0f * a2 * a2 * t0 * t0;
                const float edge = min(1.0f, fabs(x.x) / (0.46f * len));
                const float blend = edge > 0.8f ? 0.5f * (1.0f + cos(M_PI_F * (edge - 0.8f) / 0.2f)) : 1.0f;
                return A * float2(1.0f - blend * 4.0f / denom, -blend * 16.0f * a2 * t0 / denom);
            }
            // A bump on the background with an inward phase chirp.
            const float w = 0.14f * len;
            const float chirp = -0.35f * r2 / (w * w);
            const float bump = 0.95f * A * exp(-0.5f * r2 / (w * w));
            return float2(A + bump * cos(chirp), bump * sin(chirp));
        }

        if (kind == 2u) {
            float e1, e2, v;
            if (L.rank == 1u) {
                const float sep = 0.20f * len;
                const float sc = sqrt(g / (2.0f * beta));
                const float a1 = 1.35f * A;
                const float a2 = 1.10f * A;
                v = 1.15f;
                e1 = a1 / cosh(a1 * sc * (x.x + sep));
                e2 = a2 / cosh(a2 * sc * (x.x - sep));
                return e1 * float2(cos(0.5f * v / beta * (x.x + sep)), sin(0.5f * v / beta * (x.x + sep)))
                     + e2 * float2(cos(-0.5f * v / beta * (x.x - sep)), sin(-0.5f * v / beta * (x.x - sep)));
            }
            const float sep = 0.22f * len;
            const float w = 0.12f * len;
            const float rest = r2 - x.x * x.x;
            v = 1.4f;
            e1 = 1.35f * A * exp(-0.5f * ((x.x + sep) * (x.x + sep) + rest) / (w * w));
            e2 = 1.35f * A * exp(-0.5f * ((x.x - sep) * (x.x - sep) + rest) / (w * w));
            return e1 * float2(cos(0.5f * v / beta * (x.x + sep)), sin(0.5f * v / beta * (x.x + sep)))
                 + e2 * float2(cos(-0.5f * v / beta * (x.x - sep)), sin(-0.5f * v / beta * (x.x - sep)));
        }

        if (kind == 3u) {
            return A * float2(1.0f + eps * noise.x, 0.4f * eps * noise.y);
        }

        // One lattice mode per axis. The small imaginary part puts the seed
        // on the growing eigenvector.
        float sum = 0.0f;
        for (uint d = 0; d < L.rank; ++d) {
            const float dk = 2.0f * M_PI_F / L.length[d];
            sum += cos(max(1.0f, round(s[2] / dk)) * dk * x[d]);
        }
        const float ripple = eps * sum / float(L.rank);
        return A * float2(1.0f + ripple, 0.35f * ripple);
    }
    """#

    public func coefficients(_ p: ParameterValues, dimension: Int, weight: ScaleWeight) -> [Float] {
        [Float(p["beta"] * weight.one), Float(p["g"] * weight.one), Float(-p["gSat"] * weight.one)]
    }

    public func seedParameters(_ p: ParameterValues, shape: LatticeShape, seed: UInt32) -> [Float] {
        let band = max(0.75 * criticalWavenumber(p, dimension: shape.rank, time: 0), 2 * Double(shape.dk(axis: 0)))
        return [Float(p["A"]), Float(p["eps"]), Float(p["kMode"]), Float(max(p["beta"], 0.05)), Float(max(abs(p["g"]), 0.1)), Float(band)]
    }

    public func seedUsesNoise(_ seed: UInt32, dimension: Int) -> Bool { seed == Seed.noise.rawValue }

    public func linearFrequency(k2: Double, _ p: ParameterValues, dimension: Int, time: Double) -> Double {
        p["beta"] * k2
    }

    private func response(_ p: ParameterValues) -> Double {
        -p["g"] + 2 * p["gSat"] * p["A"] * p["A"]
    }

    public func dispersion(k: Double, _ p: ParameterValues, dimension: Int, time: Double) -> DispersionPoint {
        .bogoliubov(k: k, b: p["beta"], density: p["A"] * p["A"], response: response(p))
    }

    public func criticalWavenumber(_ p: ParameterValues, dimension: Int, time: Double) -> Double {
        let r = response(p)
        return r < 0 ? p["A"] * (-2 * r / max(p["beta"], 1e-4)).squareRoot() : 0
    }

    public func referenceAmplitude(_ p: ParameterValues) -> Double { p["A"] }
    public func gradientWeight(_ p: ParameterValues) -> Double { p["beta"] }

    public func adjusted(_ p: ParameterValues, dimension: Int) -> ParameterValues {
        // Focusing collapses in finite time in two dimensions and above. Start
        // those with a little saturation; it can still be turned off by hand.
        var q = p
        if dimension >= 2, q["g"] > 0, q["gSat"] == 0 { q["gSat"] = 0.08 }
        return q
    }
}
