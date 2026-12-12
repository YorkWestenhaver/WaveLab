import Foundation

/// Which live visual an equation term lights up when selected.
public enum HighlightTarget: String, Sendable, CaseIterable {
    case none
    case timeEvolution
    case dispersionKinetic
    case nonlinearityPotential
    case totalHamiltonian
    case dispersionSpectrum
    case trapOrExpansion
    case gravityPotential
}

/// One selectable term of a displayed equation.
///
/// `latex` is typeset as mathematics. `explanation` and `analogy` are prose
/// with inline mathematics between dollar signs.
public struct EquationToken: Identifiable, Hashable, Sendable {
    public let id: String
    public let latex: String
    public let name: String
    public let role: String
    public let explanation: String
    public let analogy: String
    public let highlight: HighlightTarget

    public init(id: String, latex: String, name: String, role: String, explanation: String, analogy: String, highlight: HighlightTarget) {
        self.id = id
        self.latex = latex
        self.name = name
        self.role = role
        self.explanation = explanation
        self.analogy = analogy
        self.highlight = highlight
    }
}

/// What a parameter does, so the interface can colour and badge it without
/// knowing the model.
public enum ParameterRole: String, Sendable {
    case neutral
    case focusing        // sign decides focusing or defocusing
    case collapse
    case confinement
    case expansion
    case seedWavenumber
}

public struct ParameterDescriptor: Identifiable, Hashable, Sendable {
    public let id: String
    public let latex: String
    public let label: String
    public let range: ClosedRange<Double>
    public let step: Double
    public let defaultValue: Double
    public let format: String
    /// True when a change only takes effect on a fresh initial condition.
    public let requiresReset: Bool
    public let role: ParameterRole
    public let help: String

    public init(id: String, latex: String, label: String, range: ClosedRange<Double>, step: Double, defaultValue: Double,
                format: String = "%.2f", requiresReset: Bool = false, role: ParameterRole = .neutral, help: String) {
        self.id = id
        self.latex = latex
        self.label = label
        self.range = range
        self.step = step
        self.defaultValue = defaultValue
        self.format = format
        self.requiresReset = requiresReset
        self.role = role
        self.help = help
    }
}

/// A model's parameter values. Every declared parameter always has a value.
public struct ParameterValues: Sendable, Equatable {
    private var storage: [String: Double]

    public init(defaultsOf model: any WaveModel) {
        storage = Dictionary(uniqueKeysWithValues: model.parameters.map { ($0.id, $0.defaultValue) })
    }

    public subscript(id: String) -> Double {
        get {
            guard let value = storage[id] else { preconditionFailure("Unknown parameter \(id)") }
            return value
        }
        set {
            precondition(storage[id] != nil, "Unknown parameter \(id)")
            storage[id] = newValue
        }
    }

    public mutating func apply(_ values: [String: Double]) {
        for (id, value) in values { self[id] = value }
    }
}

public struct ModelPreset: Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let summary: String
    public let values: [String: Double]
    /// Which of the model's initial conditions to start from.
    public let seed: UInt32

    public init(id: String, name: String, summary: String, values: [String: Double], seed: UInt32) {
        self.id = id
        self.name = name
        self.summary = summary
        self.values = values
        self.seed = seed
    }
}

/// The linear response of a uniform background at wavenumber k.
public struct DispersionPoint: Sendable {
    public let k: Double
    public let omegaSquared: Double

    public init(k: Double, omegaSquared: Double) {
        self.k = k
        self.omegaSquared = omegaSquared
    }

    public var isUnstable: Bool { omegaSquared < 0 }
    public var frequency: Double { omegaSquared >= 0 ? omegaSquared.squareRoot() : 0 }
    public var growthRate: Double { omegaSquared < 0 ? (-omegaSquared).squareRoot() : 0 }

    /// Bogoliubov dispersion of `i ψ_t = −b ∇²ψ + U[ρ] ψ` about density ρ₀,
    /// where `response` is dU/dρ at wavenumber k.
    public static func bogoliubov(k: Double, b: Double, density: Double, response: Double) -> DispersionPoint {
        let bk2 = b * k * k
        return DispersionPoint(k: k, omegaSquared: bk2 * (bk2 + 2 * density * response))
    }
}

/// A field equation of the form `i ψ_t = ω(−i∇) ψ + V(|ψ|², x, Φ) ψ`.
///
/// The Swift side describes the model to the interface and packs numbers. The
/// physics the GPU runs is `metalSource`: the functions listed in
/// Kernels.metal, compiled into the solver. To add a model, write one type
/// that conforms and register it.
public protocol WaveModel: Sendable {
    var id: String { get }
    var name: String { get }
    var shortName: String { get }
    var tagline: String { get }
    var supportedDimensions: [Int] { get }

    var equation: [EquationToken] { get }
    var energy: [EquationToken] { get }
    var spectrum: [EquationToken] { get }

    var parameters: [ParameterDescriptor] { get }
    var presets: [ModelPreset] { get }

    /// Metal definitions of the model contract in Kernels.metal.
    var metalSource: String { get }
    /// True when the model defines a non-local field (WL_USES_AUX).
    var usesAuxField: Bool { get }

    /// Expansion law. `.flat` for a static background.
    func scaleFactor(_ p: ParameterValues) -> ScaleFactor

    /// Up to 16 coefficients read by the Metal functions. Multiply each
    /// coupling by `weight(n)` where it scales as a(t)^n, or by `weight.one`
    /// when it is constant; leave plain constants unweighted.
    func coefficients(_ p: ParameterValues, dimension: Int, weight: ScaleWeight) -> [Float]

    /// Up to 16 numbers read by `wl_seed_spectrum` and `wl_seed_field`.
    func seedParameters(_ p: ParameterValues, shape: LatticeShape, seed: UInt32) -> [Float]
    /// Whether this seed reads the random field.
    func seedUsesNoise(_ seed: UInt32, dimension: Int) -> Bool

    /// ω(k) of the linear operator at `time`: what `wl_linear_phase` returns
    /// per unit time. The stable time step is derived from it.
    func linearFrequency(k2: Double, _ p: ParameterValues, dimension: Int, time: Double) -> Double

    /// Linear response of the uniform background at comoving wavenumber k.
    func dispersion(k: Double, _ p: ParameterValues, dimension: Int, time: Double) -> DispersionPoint
    /// Edge of the unstable band, or 0 when every k is stable.
    func criticalWavenumber(_ p: ParameterValues, dimension: Int, time: Double) -> Double
    /// Background amplitude that peaks are measured against.
    func referenceAmplitude(_ p: ParameterValues) -> Double
    /// Weight of |∂ₓψ|² in the kinetic energy density (1D overlay).
    func gradientWeight(_ p: ParameterValues) -> Double
    /// Ω² of a harmonic trap ½Ω²r², or 0. Drawn as a bowl in the 1D view.
    func trapStrength(_ p: ParameterValues) -> Double

    /// Parameters adjusted for a dimension, e.g. a default that keeps a
    /// supercritical case bounded.
    func adjusted(_ p: ParameterValues, dimension: Int) -> ParameterValues
    /// An optional line shown under the preset, with inline mathematics
    /// between dollar signs: a derived quantity worth watching.
    func note(_ p: ParameterValues, dimension: Int, time: Double) -> String?
}

public extension WaveModel {
    var usesAuxField: Bool { false }
    func scaleFactor(_ p: ParameterValues) -> ScaleFactor { .flat }
    func seedUsesNoise(_ seed: UInt32, dimension: Int) -> Bool { false }
    func gradientWeight(_ p: ParameterValues) -> Double { 1 }
    func trapStrength(_ p: ParameterValues) -> Double { 0 }
    func adjusted(_ p: ParameterValues, dimension: Int) -> ParameterValues { p }
    func note(_ p: ParameterValues, dimension: Int, time: Double) -> String? { nil }

    func isConservative(_ p: ParameterValues) -> Bool { scaleFactor(p).isStatic }

    func preset(id: String) -> ModelPreset? { presets.first { $0.id == id } }

    /// Edge of the unstable band found by scanning the dispersion relation.
    func criticalWavenumber(_ p: ParameterValues, dimension: Int, time: Double) -> Double {
        let kMax = 16.0
        let samples = 640
        var edge = 0.0
        for i in 1...samples {
            let k = kMax * Double(i) / Double(samples)
            if dispersion(k: k, p, dimension: dimension, time: time).isUnstable { edge = k }
        }
        return edge
    }
}

/// The models the app offers, in order.
public struct ModelRegistry: Sendable {
    public let models: [any WaveModel]

    public init(models: [any WaveModel]) {
        precondition(!models.isEmpty)
        self.models = models
    }

    public static let standard = ModelRegistry(models: [CubicNLSModel(), CosmologicalNLSModel(), JeansGravityModel()])

    public func model(id: String) -> (any WaveModel)? { models.first { $0.id == id } }
}
