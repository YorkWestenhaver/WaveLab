import AppKit
import SwiftUI
import WaveLabCore

enum Theme {
    private static func adaptive(light: NSColor, dark: NSColor) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
        })
    }

    private static func rgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> NSColor {
        NSColor(srgbRed: r, green: g, blue: b, alpha: a)
    }

    static let stage = adaptive(light: rgb(0.945, 0.957, 0.978), dark: rgb(0.022, 0.042, 0.084))
    static let bar = adaptive(light: rgb(1.000, 1.000, 1.000), dark: rgb(0.035, 0.065, 0.125))
    static let sidebar = adaptive(light: rgb(0.918, 0.935, 0.962), dark: rgb(0.033, 0.060, 0.115))
    static let panel = adaptive(light: rgb(1.000, 1.000, 1.000), dark: rgb(0.043, 0.078, 0.148))
    static let well = adaptive(light: rgb(0.955, 0.966, 0.985), dark: rgb(0.024, 0.046, 0.090))

    static let ink = adaptive(light: rgb(0.075, 0.098, 0.145), dark: rgb(1.0, 1.0, 1.0))
    static let inkSecondary = adaptive(light: rgb(0.075, 0.098, 0.145, 0.74), dark: rgb(1.0, 1.0, 1.0, 0.78))
    static let inkMuted = adaptive(light: rgb(0.075, 0.098, 0.145, 0.52), dark: rgb(1.0, 1.0, 1.0, 0.52))
    static let hairline = adaptive(light: rgb(0.06, 0.09, 0.16, 0.12), dark: rgb(1.0, 1.0, 1.0, 0.11))
    static let subtleFill = adaptive(light: rgb(0.06, 0.09, 0.16, 0.05), dark: rgb(1.0, 1.0, 1.0, 0.05))

    static let kinetic = adaptive(light: rgb(0.00, 0.48, 0.72), dark: rgb(0.24, 0.88, 1.0))
    static let potential = adaptive(light: rgb(0.82, 0.28, 0.14), dark: rgb(1.0, 0.50, 0.34))
    static let total = adaptive(light: rgb(0.04, 0.56, 0.34), dark: rgb(0.30, 0.96, 0.65))
    static let unstable = adaptive(light: rgb(0.82, 0.16, 0.28), dark: rgb(1.0, 0.42, 0.52))
    static let expansion = adaptive(light: rgb(0.42, 0.24, 0.78), dark: rgb(0.68, 0.54, 1.0))
    static let gold = adaptive(light: rgb(0.72, 0.46, 0.02), dark: rgb(1.0, 0.80, 0.36))
    static let cyan = adaptive(light: rgb(0.02, 0.47, 0.74), dark: rgb(0.36, 0.84, 1.0))
    static let orange = adaptive(light: rgb(0.80, 0.34, 0.04), dark: rgb(1.0, 0.58, 0.32))
    static let measurePink = adaptive(light: rgb(0.74, 0.18, 0.54), dark: rgb(0.96, 0.56, 0.84))
    static let operationSlate = adaptive(light: rgb(0.24, 0.38, 0.60), dark: rgb(0.72, 0.82, 0.96))

    static func accent(_ target: HighlightTarget) -> Color {
        switch target {
        case .none: return Theme.cyan
        case .timeEvolution: return Theme.expansion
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
    var color: Color = Theme.ink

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
            .foregroundStyle(Theme.inkMuted)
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
            .foregroundStyle(active ? Theme.ink : Theme.inkSecondary)
            .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(active ? color.opacity(0.24) : Theme.subtleFill))
            .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).stroke(active ? color : Theme.hairline, lineWidth: active ? 1.4 : 1))
            .contentShape(Rectangle())
    }
}

extension View {
    func tile(active: Bool, color: Color = Theme.cyan) -> some View { modifier(TileStyle(active: active, color: color)) }

    func panel(highlighted: Color? = nil) -> some View {
        padding(10)
            .background(Theme.panel, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(highlighted?.opacity(0.5) ?? Theme.hairline, lineWidth: 1))
    }
}

/// Grid size written as a power: 512, 256², 128³, 32⁴.
func gridLabel(resolution: Int, dimension: Int) -> String {
    let powers = ["", "", "²", "³", "⁴"]
    return "\(resolution)\(powers[min(max(dimension, 1), 4)])"
}
