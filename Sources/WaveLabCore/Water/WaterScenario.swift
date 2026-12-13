import Foundation

/// A starting setup defined once and shared by every method that supports it:
/// where the water starts and what drives it. Two panes running the same
/// scenario in different methods show the same problem solved two ways.
///
/// A method lists the scenarios it supports as its presets, built with
/// `preset(_:summary:)`, so a preset's id names the scenario.
public enum WaterScenario: UInt32, CaseIterable, Sendable {
    case randomSea = 0
    case swell
    case drop
    case waveGroup
    case damBreak
    case beach
    case cylinder
    case island
    case tsunami
    case bore
    case taylorGreen
    case vortexPair
    case jet
    case turbulence
    case stokesWave
    case benjaminFeir
    case slosh
    case doubleDam
    case fountain

    public init?(id: String) {
        guard let match = Self.allCases.first(where: { $0.id == id }) else { return nil }
        self = match
    }

    public var id: String {
        switch self {
        case .randomSea: return "random_sea"
        case .swell: return "swell"
        case .drop: return "drop"
        case .waveGroup: return "wave_group"
        case .damBreak: return "dam_break"
        case .beach: return "beach"
        case .cylinder: return "cylinder"
        case .island: return "island"
        case .tsunami: return "tsunami"
        case .bore: return "bore"
        case .taylorGreen: return "taylor_green"
        case .vortexPair: return "vortex_pair"
        case .jet: return "jet"
        case .turbulence: return "turbulence"
        case .stokesWave: return "stokes_wave"
        case .benjaminFeir: return "benjamin_feir"
        case .slosh: return "slosh"
        case .doubleDam: return "double_dam"
        case .fountain: return "fountain"
        }
    }

    public var name: String {
        switch self {
        case .randomSea: return "Wind Sea"
        case .swell: return "Swell"
        case .drop: return "Drop in a Pond"
        case .waveGroup: return "Wave Group"
        case .damBreak: return "Dam Break"
        case .beach: return "Waves onto a Beach"
        case .cylinder: return "Flow past a Cylinder"
        case .island: return "Wave past an Island"
        case .tsunami: return "Tsunami onto a Coast"
        case .bore: return "Bore through a Gap"
        case .taylorGreen: return "Taylor–Green Vortices"
        case .vortexPair: return "Colliding Vortex Pairs"
        case .jet: return "Jet"
        case .turbulence: return "Decaying Turbulence"
        case .stokesWave: return "Stokes Wave"
        case .benjaminFeir: return "Benjamin–Feir Rogue"
        case .slosh: return "Sloshing Tank"
        case .doubleDam: return "Two Dams"
        case .fountain: return "Fountain"
        }
    }

    public var summary: String {
        switch self {
        case .randomSea: return "A sea raised by steady wind: many wavelengths and directions at once, with random phases."
        case .swell: return "Long, regular waves that have left the storm that made them, all travelling nearly the same way."
        case .drop: return "Still water with one raised bump, released from rest. Rings spread out, long waves first."
        case .waveGroup: return "A short train of waves. The crests run through the group at twice its speed."
        case .damBreak: return "A column of water held behind a wall, released at once onto a dry or shallow floor."
        case .beach: return "A wave train running up a sloping bed until it steepens."
        case .cylinder: return "A steady stream meeting a round obstacle and shedding vortices behind it."
        case .island: return "A single wave meeting a round island. It bends around both sides, runs up the shore and meets itself behind."
        case .tsunami: return "A long, low wave from deep water. It slows and grows over the shelf, steepens into a bore and floods a bay."
        case .bore: return "Water held behind a wall with one opening, released at once. A bore fans out from the gap."
        case .taylorGreen: return "A square array of vortices turning in alternate directions. Viscosity slows it at a rate known exactly."
        case .vortexPair: return "Two pairs of counter-rotating vortices sent at each other in a periodic box."
        case .jet: return "A fast stream through still water. Its edges are unstable and roll up into vortices."
        case .turbulence: return "Many small eddies set spinning at random and left alone in a periodic box."
        case .stokesWave: return "A steep regular wave: sharp crests, flat troughs. It keeps its shape and outruns a small wave of the same length."
        case .benjaminFeir: return "A regular wave train with a faint ripple in its height. The ripple feeds on the train and gathers it into a rogue wave. The Akhmediev Breather preset on the Simulation page shows the envelope of the same event."
        case .slosh: return "Still water with a tilted surface, let go. It runs from wall to wall and breaks against each."
        case .doubleDam: return "Two columns of unequal height released from opposite walls, meeting in the middle."
        case .fountain: return "A pump in the floor of a pool drives a jet up through the surface."
        }
    }

    /// This scenario as one of a method's presets.
    public func preset(_ values: [String: Double] = [:], summary: String? = nil) -> ModelPreset {
        ModelPreset(id: id, name: name, summary: summary ?? self.summary, values: values, seed: rawValue)
    }
}
