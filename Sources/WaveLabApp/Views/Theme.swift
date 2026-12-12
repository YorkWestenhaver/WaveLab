import SwiftUI
import WaveLabCore

enum Theme {
    static let stage = Color(red: 0.022, green: 0.042, blue: 0.084)
    static let bar = Color(red: 0.035, green: 0.065, blue: 0.125)
    static let sidebar = Color(red: 0.033, green: 0.060, blue: 0.115)
    static let panel = Color(red: 0.043, green: 0.078, blue: 0.148)
    static let well = Color(red: 0.024, green: 0.046, blue: 0.090)

    static let kinetic = Color(red: 0.24, green: 0.88, blue: 1.0)
    static let potential = Color(red: 1.0, green: 0.50, blue: 0.34)
    static let total = Color(red: 0.30, green: 0.96, blue: 0.65)
    static let unstable = Color(red: 1.0, green: 0.42, blue: 0.52)
    static let expansion = Color(red: 0.68, green: 0.54, blue: 1.0)
    static let gold = Color(red: 1.0, green: 0.80, blue: 0.36)
    static let cyan = Color(red: 0.36, green: 0.84, blue: 1.0)
    static let orange = Color(red: 1.0, green: 0.58, blue: 0.32)

    static func accent(_ target: HighlightTarget) -> Color {
        switch target {
        case .none: return Color(red: 0.55, green: 0.85, blue: 1.0)
        case .timeEvolution: return Color(red: 0.76, green: 0.68, blue: 1.0)
        case .dispersionKinetic: return kinetic
        case .nonlinearityPotential: return orange
        case .totalHamiltonian: return total
        case .dispersionSpectrum: return unstable
        case .trapOrExpansion: return expansion
        case .gravityPotential: return gold
        }
    }

    static func tint(_ role: ParameterRole, value: Double) -> Color {
        switch role {
        case .focusing: return value >= 0 ? orange : cyan
        case .collapse: return potential
        case .confinement, .expansion: return expansion
        case .neutral, .seedWavenumber: return cyan
        }
    }
}

/// A small capsule label, optionally with an icon.
struct Badge: View {
    let text: String
    var icon: String?
    var color: Color = .white

    var body: some View {
        HStack(spacing: 4) {
            if let icon { Image(systemName: icon).font(.system(size: 9.5)) }
            Text(text).font(.system(size: 10, weight: .semibold, design: .monospaced)).monospacedDigit()
        }
        .foregroundStyle(color)
        .padding(.horizontal, 7)
        .padding(.vertical, 2.5)
        .background(color.opacity(0.15), in: Capsule())
    }
}

struct SectionHeader: View {
    let text: String

    init(_ text: String) { self.text = text }

    var body: some View {
        Text(text)
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .foregroundStyle(Color.white.opacity(0.48))
            .padding(.top, 2)
    }
}

/// The button look used for choices: a filled, outlined tile.
struct TileStyle: ViewModifier {
    let active: Bool
    var color: Color = Theme.cyan

    func body(content: Content) -> some View {
        content
            .frame(maxWidth: .infinity)
            .padding(.vertical, 6)
            .padding(.horizontal, 5)
            .foregroundStyle(active ? .white : Color.white.opacity(0.72))
            .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(active ? color.opacity(0.36) : Color.white.opacity(0.05)))
            .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).stroke(active ? color : Color.white.opacity(0.10), lineWidth: active ? 1.4 : 1))
            .contentShape(Rectangle())
    }
}

extension View {
    func tile(active: Bool, color: Color = Theme.cyan) -> some View { modifier(TileStyle(active: active, color: color)) }

    func panel(highlighted: Color? = nil) -> some View {
        padding(10)
            .background(Theme.panel, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(highlighted?.opacity(0.5) ?? Color.white.opacity(0.11), lineWidth: 1))
    }
}

/// Grid size written as a power: 512, 256², 128³, 32⁴.
func gridLabel(resolution: Int, dimension: Int) -> String {
    let powers = ["", "", "²", "³", "⁴"]
    return "\(resolution)\(powers[min(max(dimension, 1), 4)])"
}
