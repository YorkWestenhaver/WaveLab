import Foundation

/// The cosmological scale factor a(t), with a(0) = 1.
///
/// A model written in comoving coordinates has coefficients that are powers of
/// a(t). The integrator needs their time integrals over each split-step stage,
/// and every law here has them in closed form.
public enum ScaleFactor: Sendable, Equatable {
    /// No expansion: a = 1.
    case flat
    /// de Sitter: a = exp(H t).
    case deSitter(hubble: Double)
    /// a = (1 + rate t)^exponent. Matter domination is exponent 2/3.
    case powerLaw(rate: Double, exponent: Double)

    /// Matter-dominated expansion with Hubble rate `hubble` at t = 0.
    public static func matterDominated(hubble: Double) -> ScaleFactor {
        hubble == 0 ? .flat : .powerLaw(rate: 1.5 * hubble, exponent: 2.0 / 3.0)
    }

    public var isStatic: Bool {
        switch self {
        case .flat: return true
        case .deSitter(let h): return h == 0
        case .powerLaw(let r, let p): return r == 0 || p == 0
        }
    }

    public func a(_ t: Double) -> Double {
        switch self {
        case .flat: return 1
        case .deSitter(let h): return exp(h * t)
        case .powerLaw(let r, let p): return pow(max(1 + r * t, 1e-9), p)
        }
    }

    /// The integral of a(t)^n from t0 to t1. Negative when t1 < t0.
    public func integral(power n: Double, from t0: Double, to t1: Double) -> Double {
        if isStatic || n == 0 { return t1 - t0 }
        switch self {
        case .flat:
            return t1 - t0
        case .deSitter(let h):
            let rate = n * h
            return exp(rate * t0) * expm1(rate * (t1 - t0)) / rate
        case .powerLaw(let r, let p):
            let b0 = max(1 + r * t0, 1e-9)
            let b1 = max(1 + r * t1, 1e-9)
            let m = n * p + 1
            if abs(m) < 1e-12 { return log(b1 / b0) / r }
            // b0^m * ((b1/b0)^m - 1) keeps precision when the interval is short.
            return pow(b0, m) * expm1(m * log(b1 / b0)) / (r * m)
        }
    }
}

/// What a model multiplies its couplings by. For a split-step stage it is the
/// time integral of a^n over the stage; for an energy it is a^n at one time.
public struct ScaleWeight: Sendable {
    let law: ScaleFactor
    let t0: Double
    let t1: Double?

    /// Weight for a stage running from `t0` to `t1`.
    public init(_ law: ScaleFactor, from t0: Double, to t1: Double) {
        self.law = law
        self.t0 = t0
        self.t1 = t1
    }

    /// Instantaneous weight at `time`.
    public init(_ law: ScaleFactor, at time: Double) {
        self.law = law
        self.t0 = time
        self.t1 = nil
    }

    public func callAsFunction(_ power: Double) -> Double {
        if let t1 { return law.integral(power: power, from: t0, to: t1) }
        return pow(law.a(t0), power)
    }

    /// The weight of a constant coupling: the stage length, or 1.
    public var one: Double { self(0) }
}
