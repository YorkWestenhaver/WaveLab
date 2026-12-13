import Foundation
import Metal

/// How faithful a method is meant to be.
public enum WaterTier: String, Sendable {
    /// What a game engine runs: cheap, stable, tuned to look right.
    case game = "GAME"
    /// What a wave or flow study runs: it converges to the equations it names.
    case accurate = "ACCURATE"
}

/// One measured quantity a method reports every frame and the charts plot.
public struct DiagnosticSeries: Identifiable, Hashable, Sendable {
    public enum Role: Sendable {
        case kinetic
        case potential
        case total
        case other
    }

    public let id: String
    public let latex: String
    public let name: String
    public let role: Role
    public let format: String

    public init(id: String, latex: String, name: String, role: Role = .other, format: String = "%+.3f") {
        self.id = id
        self.latex = latex
        self.name = name
        self.role = role
        self.format = format
    }
}

/// A labelled number shown over the pane, such as the significant wave height.
public struct WaterReadout: Hashable, Sendable {
    public let latex: String
    public let value: Double
    /// A format for `value`, with its unit, e.g. "%.2f m".
    public let format: String

    public init(latex: String, value: Double, format: String) {
        self.latex = latex
        self.value = value
        self.format = format
    }

    public var text: String { String(format: format, value) }
}

/// Curves across the box, such as the surface along the centreline beside an
/// exact solution. The second instrument panel draws them for a method that
/// reports no spectrum.
public struct WaterProfile: Sendable {
    public struct Curve: Sendable {
        public let latex: String
        /// Equally spaced across the box. Every curve of a profile has the same count.
        public let values: [Float]
        /// Picks the colour: `.total` for what is measured, `.other` for a reference.
        public let role: DiagnosticSeries.Role
        /// True for a curve the measured ones are judged against, such as an
        /// exact solution. It is drawn dashed, over the others.
        public let isReference: Bool

        public init(latex: String, values: [Float], role: DiagnosticSeries.Role = .total, isReference: Bool = false) {
            self.latex = latex
            self.values = values
            self.role = role
            self.isReference = isReference
        }
    }

    /// The panel's heading, in capitals like the others.
    public let title: String
    public let curves: [Curve]

    public init(title: String, curves: [Curve]) {
        self.title = title
        self.curves = curves
    }
}

/// What a solver read back from the GPU after a frame.
public struct WaterMeasurement: Sendable {
    /// One value per entry of the method's `series`.
    public var values: [Double]
    public var readouts: [WaterReadout]
    /// Amplitude per shell of wavenumber, equal-width shells up to `spectrumMaxK`.
    public var spectrum: [Float]
    public var spectrumMaxK: Double
    /// Shown in place of the spectrum when `spectrum` is empty.
    public var profile: WaterProfile?
    /// Why the run cannot continue, when it cannot.
    public var failure: String?

    public init(values: [Double], readouts: [WaterReadout] = [], spectrum: [Float] = [], spectrumMaxK: Double = 0,
                profile: WaterProfile? = nil, failure: String? = nil) {
        self.values = values
        self.readouts = readouts
        self.spectrum = spectrum
        self.spectrumMaxK = spectrumMaxK
        self.profile = profile
        self.failure = failure
    }
}

/// A frame's measurement with the clock and the values the run started from.
public struct WaterDiagnostics: Sendable {
    public var time: Double = 0
    public var stepCount: Int = 0
    /// GPU execution time of the frame that produced this.
    public var gpuMilliseconds: Double = 0
    public var measurement = WaterMeasurement(values: [])
    public var initialValues: [Double] = []

    public init() {}

    public var failed: Bool { measurement.failure != nil }

    /// Change of series `index` since the start, relative to its starting size.
    public func relativeDrift(series index: Int) -> Double {
        guard measurement.values.indices.contains(index), initialValues.indices.contains(index) else { return 0 }
        return abs(measurement.values[index] - initialValues[index]) / max(abs(initialValues[index]), 1e-12)
    }

    public func spectrumK(bin: Int) -> Double {
        measurement.spectrum.isEmpty ? 0 : (Double(bin) + 0.5) * measurement.spectrumMaxK / Double(measurement.spectrum.count)
    }
}

/// A way of drawing a water state. The set is open: the app maps each key to
/// a drawer, and a method that needs a new picture adds a key and a drawer.
public struct WaterView: Hashable, Sendable {
    public let key: String

    public init(key: String) { self.key = key }

    /// A height field over a rectangle. `buffers[0]` holds one float4 per
    /// site, x fastest: (elevation, horizontal displacement x, displacement
    /// y, foam in 0...1). `scalars` are (length x, length y, a height that
    /// counts as large for this state, still-water depth), in metres.
    ///
    /// `buffers[1]` is optional: one float per site, the elevation of the
    /// bed, measured from the same level as the surface. With it the field
    /// ends at the box's walls and does not wrap, sites are cell centres, the
    /// elevation of a dry site is the bed's, and the depth in `scalars` is
    /// the deepest the bed lies below the still-water level.
    public static let surface = WaterView(key: "surface")
}

/// What a renderer needs to draw the current water state. Buffers are
/// replaced, never resized, so a renderer holding an old picture stays valid.
public struct WaterPicture: @unchecked Sendable {
    public let view: WaterView
    public let buffers: [MTLBuffer]
    public let scalars: [Float]
    /// Elements to draw when the view is not a lattice, such as particles.
    public let count: Int

    public init(view: WaterView, buffers: [MTLBuffer], scalars: [Float], count: Int = 0) {
        self.view = view
        self.buffers = buffers
        self.scalars = scalars
        self.count = count
    }
}

public struct WaterRenderState: @unchecked Sendable {
    public let shape: LatticeShape
    public let picture: WaterPicture
    /// Increases every time the state changes.
    public let revision: UInt64
}

/// Something dropped into the water from outside.
public struct WaterDisturbance: Sendable {
    /// Where, in box coordinates centred on the origin, in metres.
    public var position: SIMD2<Float>
    public var radius: Float
    /// Signed size in the method's own measure, about one for a firm tap.
    public var strength: Float
    /// How fast the pointer was moving across the box, in metres per second
    /// of wall-clock time. Zero for a tap.
    public var velocity: SIMD2<Float>

    public init(position: SIMD2<Float>, radius: Float, strength: Float, velocity: SIMD2<Float> = .zero) {
        self.position = position
        self.radius = radius
        self.strength = strength
        self.velocity = velocity
    }
}

/// One way of simulating water.
///
/// The Swift type describes the method to the interface and builds its
/// solver. To add a method: write a type that conforms, a solver, and a
/// kernel file, and add the type to `WaterRegistry.standard`. A method whose
/// state no existing `WaterView` can draw also adds a view and its drawer.
public protocol WaterMethod: ModelDescription {
    var tier: WaterTier { get }
    /// True when the scheme can run time backwards.
    var isReversible: Bool { get }

    /// What the energy chart plots, in order.
    var series: [DiagnosticSeries] { get }
    /// Index in `series` of a quantity the exact dynamics conserve, if any.
    var conservedSeries: Int? { get }

    /// Points per axis offered, smallest first.
    func resolutions(dimension: Int) -> [Int]
    func defaultResolution(dimension: Int) -> Int
    /// The heading over the resolution picker, in capitals.
    var resolutionHeading: String { get }
    /// What a resolution is called, for a method whose resolution is not a
    /// grid side, such as a particle count. Nil for the usual grid label.
    func resolutionLabel(_ resolution: Int, dimension: Int) -> String?
    /// One line under the resolution picker. Nil for the cell size.
    func resolutionNote(_ resolution: Int, dimension: Int, _ p: ParameterValues) -> String?
    func lattice(dimension: Int, resolution: Int, _ p: ParameterValues) -> LatticeShape
    /// Simulated seconds one display frame covers at normal speed.
    func frameTime(_ p: ParameterValues) -> Double

    /// ω(k) of small waves on still water, or nil when the method has none.
    func frequency(k: Double, _ p: ParameterValues) -> Double?
    /// The amplitude the measured spectrum should show in a shell of width
    /// `binWidth` at wavenumber k, or nil when the scenario prescribes none.
    func spectrumTarget(k: Double, binWidth: Double, _ p: ParameterValues, scenario: WaterScenario) -> Double?
    /// An optional line shown under the scenario, with inline mathematics
    /// between dollar signs.
    func note(_ p: ParameterValues, scenario: WaterScenario) -> String?

    func makeSolver(context: GPUContext) throws -> any WaterSolver
}

public extension WaterMethod {
    var isReversible: Bool { false }
    var conservedSeries: Int? { nil }
    func resolutions(dimension: Int) -> [Int] { LatticeShape.resolutions(dimension: dimension) }
    func defaultResolution(dimension: Int) -> Int { LatticeShape.defaultResolution(dimension: dimension) }
    var resolutionHeading: String { "GRID" }
    func resolutionLabel(_ resolution: Int, dimension: Int) -> String? { nil }
    func resolutionNote(_ resolution: Int, dimension: Int, _ p: ParameterValues) -> String? { nil }
    func frameTime(_ p: ParameterValues) -> Double { 1.0 / 60.0 }
    func frequency(k: Double, _ p: ParameterValues) -> Double? { nil }
    func spectrumTarget(k: Double, binWidth: Double, _ p: ParameterValues, scenario: WaterScenario) -> Double? { nil }
    func note(_ p: ParameterValues, scenario: WaterScenario) -> String? { nil }

    /// The scenarios this method can start from, in preset order.
    var scenarios: [WaterScenario] { presets.compactMap { WaterScenario(id: $0.id) } }
}

/// The state of one method on one lattice, and how to advance and measure it.
///
/// A solver only encodes GPU work and reads results back. `WaterSimulation`
/// owns the clock, the frame pacing and the baseline, so those behave the
/// same for every method. Not thread-safe.
public protocol WaterSolver: AnyObject {
    var picture: WaterPicture { get }
    /// The largest stable step in the current state. Infinite when any step
    /// length is exact.
    var stableStep: Double { get }

    /// Builds the scenario's starting state. May block on the GPU.
    func configure(parameters: ParameterValues, shape: LatticeShape, scenario: WaterScenario) throws
    func setParameters(_ parameters: ParameterValues)
    func encodeDisturbance(_ disturbance: WaterDisturbance, commands: MTLCommandBuffer)
    func encodeSteps(_ steps: Int, dt: Double, commands: MTLCommandBuffer)
    /// Encodes whatever turns the state into the picture and the reduced
    /// numbers `readMeasurement` reads.
    func encodeMeasurement(commands: MTLCommandBuffer)
    /// Call after the commands that encoded the measurement have completed.
    func readMeasurement() -> WaterMeasurement
}

/// The methods the Water page offers, in order.
public struct WaterRegistry: Sendable {
    public let methods: [any WaterMethod]

    public init(methods: [any WaterMethod]) {
        precondition(!methods.isEmpty)
        self.methods = methods
    }

    public static let standard = WaterRegistry(methods: [LinearOceanMethod(), ShallowWaterMethod(), StableFluidsMethod(), HOSWavesMethod(),
                                                         ParticleFluidMethod()])

    public func method(id: String) -> (any WaterMethod)? { methods.first { $0.id == id } }
}
