import SwiftUI
import WaveLabCore

/// The equations of whatever the page simulates, typeset, with every term
/// selectable. Selecting a term explains it and shows the number that goes
/// with it.
struct EquationBar: View {
    let app: AppModel
    let description: any ModelDescription
    @Binding var selected: EquationToken?
    let time: Double
    let simulationMilliseconds: Double
    /// The live number that goes with a term.
    let readout: (HighlightTarget) -> String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 14) {
                WaveLabBrand(subtitle: description.shortName)
                PageSwitcher(app: app)
                Divider().frame(height: 30).overlay(Theme.hairline)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 12) {
                        group("EQUATION", color: Theme.inkMuted) {
                            ForEach(description.equation) { chip($0) }
                            MathText("=0", size: 14, color: Theme.inkSecondary)
                        }
                        group("ENERGY", color: Theme.total.opacity(0.90)) {
                            ForEach(Array(description.energy.enumerated()), id: \.element.id) { index, token in
                                chip(token)
                                if index == 0 { MathText("=", size: 14, color: Theme.inkSecondary) }
                            }
                        }
                        group(description.spectrumHeading, color: Theme.unstable.opacity(0.90)) {
                            ForEach(description.spectrum) { chip($0) }
                        }
                    }
                    .padding(.vertical, 1)
                }

                Spacer(minLength: 0)
                clock
            }

            if let token = selected {
                detail(token)
            } else {
                HStack(spacing: 6) {
                    Image(systemName: "hand.tap").font(.system(size: 11)).foregroundStyle(Theme.cyan)
                    Text("Select any term above to see what it does and to highlight its curve below.")
                        .font(.system(size: 11))
                        .foregroundStyle(Theme.inkMuted)
                    Spacer()
                }
                .padding(.horizontal, 4)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Theme.bar)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.hairline).frame(height: 1) }
    }

    private var clock: some View {
        VStack(alignment: .trailing, spacing: 1) {
            HStack(spacing: 4) {
                MathText("t", size: 12, color: Theme.ink)
                Text(String(format: "= %.2f", time))
                    .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Theme.ink)
            }
            Text(String(format: "%.0f fps · sim %.2f ms · draw %.2f ms", app.stats.framesPerSecond, simulationMilliseconds, app.stats.renderMilliseconds))
                .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Theme.inkMuted)
        }
        .monospacedDigit()
        .fixedSize()
    }

    private func group(_ title: String, color: Color, @ViewBuilder content: () -> some View) -> some View {
        HStack(alignment: .center, spacing: 5) {
            Text(title)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundStyle(color)
                .padding(.trailing, 2)
            content()
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(Theme.subtleFill, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.hairline, lineWidth: 1))
    }

    private func chip(_ token: EquationToken) -> some View {
        let isSelected = selected?.id == token.id
        let tint = Theme.accent(token.highlight)
        return Button {
            selected = isSelected ? nil : token
        } label: {
            MathText(token.latex, size: 14.5, color: isSelected ? Theme.ink : tint)
                .frame(minHeight: 22)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(tint.opacity(isSelected ? 0.24 : 0.10)))
                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(tint.opacity(isSelected ? 1 : 0.28), lineWidth: isSelected ? 1.5 : 1))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("\(token.name): \(token.role)")
    }

    private func detail(_ token: EquationToken) -> some View {
        let tint = Theme.accent(token.highlight)
        return HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                MathText(token.latex, size: 14, color: tint)
                Text(token.name).font(.system(size: 11.5, weight: .semibold)).foregroundStyle(Theme.ink)
            }
            .fixedSize()

            VStack(alignment: .leading, spacing: 3) {
                MathProse(token.explanation, size: 11.5, color: Theme.inkSecondary)
                MathProse(token.analogy, size: 11, color: Theme.inkMuted)
            }
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)

            Spacer(minLength: 4)

            MathProse(readout(token.highlight), size: 11, color: tint, weight: .semibold)
                .monospacedDigit()
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(tint.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                .fixedSize()

            Button {
                selected = nil
            } label: {
                Image(systemName: "xmark").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.inkMuted)
            }
            .buttonStyle(.plain)
            .help("Hide the explanation")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(tint.opacity(0.08)))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(tint.opacity(0.32), lineWidth: 1))
    }
}

/// Shared WaveLab identity block used across page headers.
struct WaveLabBrand: View {
    let subtitle: String

    var body: some View {
        HStack(spacing: 8) {
            ZStack {
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(LinearGradient(colors: [Color(red: 0.12, green: 0.72, blue: 0.94), Color(red: 0.35, green: 0.42, blue: 0.96)],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
                    .frame(width: 28, height: 28)
                Image(systemName: "waveform.path.ecg").font(.system(size: 14, weight: .bold)).foregroundStyle(.white)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text("WaveLab").font(.system(size: 13, weight: .bold, design: .rounded)).foregroundStyle(Theme.ink)
                Text(subtitle)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(Theme.cyan)
            }
        }
        .fixedSize()
    }
}

/// Segmented capsule that switches between the pages.
struct PageSwitcher: View {
    @Bindable var app: AppModel

    var body: some View {
        HStack(spacing: 3) {
            ForEach(AppPage.allCases) { page in
                let active = app.activePage == page
                Button {
                    app.select(page: page)
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: page.icon).font(.system(size: 10.5, weight: .semibold))
                        Text(page.rawValue).font(.system(size: 11.5, weight: .semibold))
                    }
                    .foregroundStyle(active ? Theme.ink : Theme.inkMuted)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(
                        Capsule().fill(active ? Theme.cyan.opacity(0.20) : Color.clear)
                    )
                    .overlay(
                        Capsule().stroke(active ? Theme.cyan.opacity(0.75) : Color.clear, lineWidth: 1)
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(Theme.subtleFill, in: Capsule())
        .overlay(Capsule().stroke(Theme.hairline, lineWidth: 1))
        .fixedSize()
    }
}
