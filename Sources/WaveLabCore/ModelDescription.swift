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

    public init(defaultsOf model: any ModelDescription) {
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

/// What the interface needs to know about anything it can simulate: its name,
/// its equations term by term, its parameters and its presets. A wave model
/// and a water method both describe themselves this way, so the equation bar,
/// the sidebar and the charts serve either.
public protocol ModelDescription: Sendable {
    var id: String { get }
    var name: String { get }
    var shortName: String { get }
    var tagline: String { get }
    var supportedDimensions: [Int] { get }

    var equation: [EquationToken] { get }
    var energy: [EquationToken] { get }
    var spectrum: [EquationToken] { get }
    /// What the interface calls the `spectrum` terms.
    var spectrumHeading: String { get }

    var parameters: [ParameterDescriptor] { get }
    var presets: [ModelPreset] { get }
}

public extension ModelDescription {
    var spectrumHeading: String { "SPECTRUM" }

    func preset(id: String) -> ModelPreset? { presets.first { $0.id == id } }

    /// Every selectable term, in display order.
    var tokens: [EquationToken] { equation + energy + spectrum }
}
