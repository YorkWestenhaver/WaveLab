import Foundation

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
public protocol WaveModel: ModelDescription {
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
