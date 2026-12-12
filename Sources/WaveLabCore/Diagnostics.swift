import Foundation
import Metal

/// Conserved quantities and peak measures of the field at one time.
public struct DiagnosticsSnapshot: Sendable {
    public var time: Double = 0
    public var stepCount: Int = 0
    public var kineticEnergy: Double = 0
    public var potentialEnergy: Double = 0
    public var mass: Double = 0
    /// Largest |ψ| of the simulated (comoving) field.
    public var maxAmplitude: Double = 0
    public var referenceAmplitude: Double = 1
    public var initialHamiltonian: Double = 0
    public var initialMass: Double = 0
    /// a(t) of the model's expansion law.
    public var scaleFactor: Double = 1
    public var dimension: Int = 1
    public var collapsed: Bool = false
    /// Share of the mass at wavenumbers beyond two thirds of the Nyquist limit.
    public var gridScaleFraction: Double = 0
    /// GPU execution time of the frame that produced this snapshot.
    public var gpuMilliseconds: Double = 0
    /// Radial spectrum: root of the summed |ψ̂(k)|² / N² in equal-width shells.
    public var spectrum: [Float] = []
    public var spectrumMaxK: Double = 0

    public init() {}

    public var hamiltonian: Double { kineticEnergy + potentialEnergy }

    public var hamiltonianDrift: Double { abs(hamiltonian - initialHamiltonian) }

    /// Drift relative to the size of the terms that have to cancel.
    public var relativeHamiltonianDrift: Double {
        hamiltonianDrift / max(abs(kineticEnergy) + abs(potentialEnergy), abs(initialHamiltonian), 1e-12)
    }

    public var relativeMassDrift: Double { abs(mass - initialMass) / max(abs(initialMass), 1e-12) }

    /// Peak over background. Expansion dilutes both alike, so the ratio is the
    /// same in comoving and physical variables.
    public var peakRatio: Double {
        referenceAmplitude > 1e-4 ? maxAmplitude / referenceAmplitude : maxAmplitude
    }

    /// Physical amplitude is the comoving amplitude times a^(−d/2).
    public var dilution: Double { pow(scaleFactor, -0.5 * Double(dimension)) }
    public var physicalMaxAmplitude: Double { maxAmplitude * dilution }

    public func spectrumK(bin: Int) -> Double {
        spectrum.isEmpty ? 0 : (Double(bin) + 0.5) * spectrumMaxK / Double(spectrum.count)
    }
}

/// The buffers a renderer needs to draw the current field. Buffers are
/// replaced, never resized, so a renderer holding an old state stays valid.
public struct RenderState: @unchecked Sendable {
    public let shape: LatticeShape
    public let field: MTLBuffer
    /// 1D only: local gradient energy density, one float per site.
    public let gradientDensity: MTLBuffer
    /// 1D only: local potential energy density, one float per site.
    public let potentialDensity: MTLBuffer
    /// Increases every time the field changes.
    public let revision: UInt64
}
