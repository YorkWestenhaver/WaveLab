import AppKit
import SwiftUI

/// Interactive Notes page with Massey-style symbol hover/click callouts, base SI unit tables,
/// 4x4 Stress-Energy inspector, copy support, system Light/Dark adaptation, and toggleable box-grid notation.
struct NotesView: View {
    @Bindable var app: AppModel

    @State private var selectedChapterID: String = NotesLibrary.chapters.first?.id ?? "lin-alg-vectors"
    @State private var hoveredSymbolID: String?
    @State private var pinnedSymbolID: String? = "box_shape"
    @State private var glossaryQuery: String = ""

    private var activeChapter: NoteChapter {
        NotesLibrary.chapters.first { $0.id == selectedChapterID } ?? NotesLibrary.chapters[0]
    }

    private var activeSymbolID: String? { hoveredSymbolID ?? pinnedSymbolID }
    private var activeEntry: SymbolEntry? { activeSymbolID.flatMap(SymbolCatalog.entry(for:)) }

    var body: some View {
        VStack(spacing: 0) {
            NotesHeaderBar(app: app)

            HStack(spacing: 0) {
                NotesNavigationSidebar(
                    selectedChapterID: $selectedChapterID,
                    glossaryQuery: $glossaryQuery,
                    activeSymbolID: activeSymbolID,
                    pinnedSymbolID: pinnedSymbolID,
                    settings: app.notesSettings,
                    onHover: { hoveredSymbolID = $0 },
                    onPin: { togglePin($0) }
                )

                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        chapterBanner(activeChapter)

                        ForEach(activeChapter.cards) { card in
                            NoteCardView(
                                card: card,
                                settings: app.notesSettings,
                                activeSymbolID: activeSymbolID,
                                pinnedSymbolID: pinnedSymbolID,
                                onHover: { hoveredSymbolID = $0 },
                                onPin: { togglePin($0) }
                            )
                        }
                    }
                    .padding(20)
                    .frame(maxWidth: 820, alignment: .leading)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .textSelection(.enabled)
                }
                .background(Theme.stage)

                SymbolCalloutInspector(
                    entry: activeEntry,
                    isPinned: pinnedSymbolID != nil && pinnedSymbolID == activeSymbolID,
                    isHoveredPreview: hoveredSymbolID != nil && hoveredSymbolID != pinnedSymbolID,
                    settings: app.notesSettings,
                    onUnpin: { pinnedSymbolID = nil }
                )
            }
        }
    }

    private func togglePin(_ symbolID: String) {
        pinnedSymbolID = (pinnedSymbolID == symbolID) ? nil : symbolID
    }

    private func chapterBanner(_ chapter: NoteChapter) -> some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: chapter.icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(Theme.cyan)
                .frame(width: 34, height: 34)
                .background(Theme.cyan.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))

            VStack(alignment: .leading, spacing: 3) {
                MathProse(chapter.title, size: 18, color: Theme.ink, weight: .bold)
                MathProse(chapter.summary, size: 12.5, color: Theme.inkSecondary)
            }
        }
        .padding(.bottom, 4)
    }
}

// MARK: - Top Header Bar

private struct NotesHeaderBar: View {
    @Bindable var app: AppModel

    var body: some View {
        let s = app.notesSettings
        HStack(spacing: 12) {
            WaveLabBrand(subtitle: "Notes & Symbols")
            PageSwitcher(app: app)

            Divider().frame(height: 24).overlay(Theme.hairline)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    togglePill(
                        icon: "squareshape.split.2x2",
                        label: "Box Matrix Shape",
                        isOn: Binding(get: { s.useBoxMatrixNotation }, set: { s.useBoxMatrixNotation = $0 }),
                        tint: Theme.gold
                    )
                    togglePill(
                        icon: "paintpalette",
                        label: "Color Roles",
                        isOn: Binding(get: { s.colorCodeSymbols }, set: { s.colorCodeSymbols = $0 }),
                        tint: Theme.cyan
                    )
                    togglePill(
                        icon: "ruler",
                        label: "Base SI Units",
                        isOn: Binding(get: { s.showBaseSIUnits }, set: { s.showBaseSIUnits = $0 }),
                        tint: Theme.orange
                    )
                    togglePill(
                        icon: "tag",
                        label: "Physics Aliases",
                        isOn: Binding(get: { s.showPhysicsJargon }, set: { s.showPhysicsJargon = $0 }),
                        tint: Theme.expansion
                    )
                }
            }

            Spacer(minLength: 0)

            Text("Hover any symbol · Click to pin · Select or Copy")
                .font(.system(size: 11))
                .foregroundStyle(Theme.inkMuted)
                .fixedSize()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Theme.bar)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.hairline).frame(height: 1) }
    }

    private func togglePill(icon: String, label: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: icon).font(.system(size: 10.5, weight: .semibold))
                Text(label).font(.system(size: 11, weight: .semibold))
            }
            .foregroundStyle(isOn.wrappedValue ? Theme.ink : Theme.inkMuted)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(
                Capsule().fill(isOn.wrappedValue ? tint.opacity(0.20) : Theme.subtleFill)
            )
            .overlay(
                Capsule().stroke(isOn.wrappedValue ? tint.opacity(0.80) : Theme.hairline, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Left Sidebar (Chapters + Glossary)

private struct NotesNavigationSidebar: View {
    @Binding var selectedChapterID: String
    @Binding var glossaryQuery: String
    let activeSymbolID: String?
    let pinnedSymbolID: String?
    let settings: NotesSettings
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    private var filteredEntries: [SymbolEntry] {
        let q = glossaryQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return SymbolCatalog.entries }
        return SymbolCatalog.entries.filter {
            $0.title.lowercased().contains(q)
                || $0.latex.lowercased().contains(q)
                || $0.summary.lowercased().contains(q)
                || $0.fields.contains { $0.name.lowercased().contains(q) || $0.field.lowercased().contains(q) }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionHeader("TOPICS")
                .padding(.horizontal, 12)
                .padding(.top, 12)

            VStack(spacing: 4) {
                ForEach(NotesLibrary.chapters) { chapter in
                    let selected = chapter.id == selectedChapterID
                    Button {
                        selectedChapterID = chapter.id
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: chapter.icon)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(selected ? Theme.cyan : Theme.inkMuted)
                                .frame(width: 18)
                            Text(chapter.title)
                                .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                                .foregroundStyle(selected ? Theme.ink : Theme.inkSecondary)
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .fill(selected ? Theme.cyan.opacity(0.16) : Color.clear)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .stroke(selected ? Theme.cyan.opacity(0.45) : Color.clear, lineWidth: 1)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 8)

            Divider().overlay(Theme.hairline).padding(.horizontal, 12)

            SectionHeader("SYMBOL GLOSSARY (\(filteredEntries.count))")
                .padding(.horizontal, 12)

            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.inkMuted)
                TextField("Search symbol or name…", text: $glossaryQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Theme.ink)
                if !glossaryQuery.isEmpty {
                    Button { glossaryQuery = "" } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(Theme.inkMuted)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.hairline, lineWidth: 1))
            .padding(.horizontal, 10)

            ScrollView {
                LazyVStack(spacing: 3) {
                    ForEach(filteredEntries) { entry in
                        let isSelected = activeSymbolID == entry.id
                        let isPinned = pinnedSymbolID == entry.id
                        let tint = settings.colorCodeSymbols ? entry.role.color : Theme.cyan
                        Button {
                            onPin(entry.id)
                        } label: {
                            HStack(spacing: 8) {
                                MathText(entry.latex, size: 12, color: tint)
                                    .frame(minWidth: 34, alignment: .leading)
                                MathProse(entry.title, size: 11.5, color: isSelected ? Theme.ink : Theme.inkSecondary, weight: isSelected ? .semibold : .regular)
                                    .lineLimit(1)
                                Spacer(minLength: 0)
                                if isPinned {
                                    Image(systemName: "pin.fill")
                                        .font(.system(size: 9))
                                        .foregroundStyle(tint)
                                }
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(
                                RoundedRectangle(cornerRadius: 6)
                                    .fill(isSelected ? tint.opacity(0.16) : Color.clear)
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .onHover { inside in
                            onHover(inside ? entry.id : nil)
                        }
                    }
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 12)
            }
        }
        .frame(width: 248)
        .background(Theme.sidebar)
        .overlay(alignment: .trailing) { Rectangle().fill(Theme.hairline).frame(width: 1) }
    }
}

// MARK: - Reading Cards & Blocks

private struct NoteCardView: View {
    let card: NoteCard
    let settings: NotesSettings
    let activeSymbolID: String?
    let pinnedSymbolID: String?
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    MathProse(card.title, size: 15, color: Theme.ink, weight: .bold)
                    if let subtitle = card.subtitle {
                        MathProse(subtitle, size: 12, color: Theme.inkMuted)
                    }
                }
                Spacer(minLength: 8)
                CopyButton(text: card.copyableMarkdown(useBoxNotation: settings.useBoxMatrixNotation), label: "Copy")
            }

            ForEach(card.blocks) { block in
                switch block {
                case .prose(_, let text):
                    MathProse(text, size: 13, color: Theme.inkSecondary)
                        .lineSpacing(4)
                case .bullets(_, let items):
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Circle()
                                    .fill(Theme.cyan.opacity(0.80))
                                    .frame(width: 5, height: 5)
                                    .offset(y: -2)
                                MathProse(item, size: 12.5, color: Theme.inkSecondary)
                                    .lineSpacing(3.5)
                            }
                        }
                    }
                case .equation(let eq):
                    InteractiveEquationCard(
                        equation: eq,
                        settings: settings,
                        activeSymbolID: activeSymbolID,
                        pinnedSymbolID: pinnedSymbolID,
                        onHover: onHover,
                        onPin: onPin
                    )
                case .callout(_, let title, let accent, let text):
                    HStack(alignment: .top, spacing: 10) {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(accent.color)
                            .frame(width: 3)
                        VStack(alignment: .leading, spacing: 4) {
                            MathProse(title, size: 12.5, color: accent.color, weight: .bold)
                            MathProse(text, size: 12.5, color: Theme.inkSecondary)
                                .lineSpacing(3.5)
                        }
                    }
                    .padding(11)
                    .background(accent.color.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(accent.color.opacity(0.28), lineWidth: 1))
                case .siTable(_, let rows):
                    SIUnitTableView(
                        rows: rows,
                        settings: settings,
                        activeSymbolID: activeSymbolID,
                        onHover: onHover,
                        onPin: onPin
                    )
                case .stressEnergyMatrix:
                    StressEnergyMatrixView(
                        settings: settings,
                        activeSymbolID: activeSymbolID,
                        onHover: onHover,
                        onPin: onPin
                    )
                case .widget(_, let spec):
                    MathWidgetView(spec: spec)
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).stroke(Theme.hairline, lineWidth: 1))
    }
}

private struct InteractiveEquationCard: View {
    let equation: InteractiveEquation
    let settings: NotesSettings
    let activeSymbolID: String?
    let pinnedSymbolID: String?
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 8) {
                if let label = equation.label {
                    MathProse(label, size: 10, color: Theme.inkMuted, weight: .bold)
                }
                Spacer(minLength: 4)
                CopyButton(text: equation.copyableLatex(useBoxNotation: settings.useBoxMatrixNotation), label: "LaTeX")
            }

            WrappingFlowLayout(spacing: 4, lineSpacing: 8) {
                ForEach(equation.pieces) { piece in
                    pieceView(piece)
                }
            }

            if let caption = equation.caption {
                MathProse(caption, size: 11.5, color: Theme.inkMuted)
                    .lineSpacing(3)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.well, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).stroke(Theme.hairline, lineWidth: 1))
    }

    @ViewBuilder
    private func pieceView(_ piece: EquationPiece) -> some View {
        switch piece {
        case .sym(_, let symbolID, let overrideLatex):
            if let entry = SymbolCatalog.entry(for: symbolID) {
                SymbolTokenChip(
                    entry: entry,
                    latex: overrideLatex ?? entry.latex,
                    size: 16,
                    settings: settings,
                    isHighlighted: activeSymbolID == symbolID,
                    isPinned: pinnedSymbolID == symbolID,
                    onHover: onHover,
                    onPin: onPin
                )
            }
        case .plain(_, let latex):
            MathText(latex, size: 16, color: Theme.ink)
                .padding(.horizontal, 2)
        case .text(_, let string):
            Text(string)
                .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Theme.inkMuted)
        case .matrixSpace(_, let fieldID, let fieldLatex, let rowsID, let rowsLatex, let colsID, let colsLatex):
            MatrixShapeView(
                fieldSymbolID: fieldID,
                fieldLatex: fieldLatex,
                rowsSymbolID: rowsID,
                rowsLatex: rowsLatex,
                colsSymbolID: colsID,
                colsLatex: colsLatex,
                settings: settings,
                activeSymbolID: activeSymbolID,
                pinnedSymbolID: pinnedSymbolID,
                onHover: onHover,
                onPin: onPin
            )
        case .unitTag(_, let latex):
            if settings.showBaseSIUnits {
                HStack(spacing: 4) {
                    Text("SI")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(Theme.orange)
                    MathText(latex, size: 12, color: Theme.orange)
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(Theme.orange.opacity(0.12), in: Capsule())
                .overlay(Capsule().stroke(Theme.orange.opacity(0.32), lineWidth: 1))
            }
        }
    }
}

private struct SymbolTokenChip: View {
    let entry: SymbolEntry
    let latex: String
    var size: CGFloat = 16
    let settings: NotesSettings
    let isHighlighted: Bool
    let isPinned: Bool
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    var body: some View {
        let tint = settings.colorCodeSymbols ? entry.role.color : Theme.cyan
        Button {
            onPin(entry.id)
        } label: {
            MathText(latex, size: size, color: isHighlighted ? Theme.ink : tint)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(tint.opacity(isHighlighted ? 0.24 : 0.11))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .stroke(tint.opacity(isPinned ? 0.95 : (isHighlighted ? 0.75 : 0.28)), lineWidth: isPinned ? 1.5 : 1)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { inside in
            onHover(inside ? entry.id : nil)
        }
        .contextMenu {
            Button("Copy LaTeX ($\(latex)$)") { Copyboard.write(latex) }
            Button("Copy Explanation") { Copyboard.write(entry.copyableText(includePhysics: settings.showPhysicsJargon)) }
        }
    }
}

/// Renders matrix dimension notation either as York's pixel-centered box-grid glyph
/// (width centered above ⊞ centered above field, height centered on right crossbar)
/// or as standard C^{m x n}. Each piece is individually hoverable and clickable.
private struct MatrixShapeView: View {
    let fieldSymbolID: String
    let fieldLatex: String
    let rowsSymbolID: String
    let rowsLatex: String
    let colsSymbolID: String
    let colsLatex: String
    let settings: NotesSettings
    let activeSymbolID: String?
    let pinnedSymbolID: String?
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    var body: some View {
        if settings.useBoxMatrixNotation {
            boxNotation
        } else {
            standardNotation
        }
    }

    private var boxNotation: some View {
        HStack(alignment: .center, spacing: 0) {
            VStack(spacing: 2) {
                compactToken(colsSymbolID, latex: colsLatex, size: 11)

                QuadrantGridGlyph(
                    color: roleColor("box_shape"),
                    highlighted: activeSymbolID == "box_shape"
                )
                .onHover { inside in onHover(inside ? "box_shape" : nil) }
                .onTapGesture { onPin("box_shape") }
                .overlay(alignment: .trailing) {
                    compactToken(rowsSymbolID, latex: rowsLatex, size: 11)
                        .fixedSize()
                        .alignmentGuide(.trailing) { d in d[.leading] - 3 }
                }

                compactToken(fieldSymbolID, latex: fieldLatex, size: 16)
            }
            .padding(.trailing, 20)
        }
        .padding(.horizontal, 4)
        .padding(.vertical, 2)
    }

    private var standardNotation: some View {
        HStack(alignment: .top, spacing: 2) {
            compactToken(fieldSymbolID, latex: fieldLatex, size: 16)
            HStack(spacing: 1) {
                compactToken(rowsSymbolID, latex: rowsLatex, size: 11)
                MathText(#"\times"#, size: 10, color: Theme.inkMuted)
                compactToken(colsSymbolID, latex: colsLatex, size: 11)
            }
            .offset(y: -3)
        }
        .padding(.horizontal, 4)
    }

    @ViewBuilder
    private func compactToken(_ symbolID: String, latex: String, size: CGFloat) -> some View {
        if let entry = SymbolCatalog.entry(for: symbolID) {
            let tint = settings.colorCodeSymbols ? entry.role.color : Theme.cyan
            let hi = activeSymbolID == symbolID
            let pin = pinnedSymbolID == symbolID
            Button {
                onPin(symbolID)
            } label: {
                MathText(latex, size: size, color: hi ? Theme.ink : tint)
                    .padding(.horizontal, 3)
                    .padding(.vertical, 1)
                    .background(RoundedRectangle(cornerRadius: 4).fill(tint.opacity(hi ? 0.24 : 0.10)))
                    .overlay(RoundedRectangle(cornerRadius: 4).stroke(tint.opacity(pin ? 0.95 : (hi ? 0.70 : 0.22)), lineWidth: 1))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .onHover { inside in onHover(inside ? symbolID : nil) }
        }
    }

    private func roleColor(_ id: String) -> Color {
        guard settings.colorCodeSymbols, let entry = SymbolCatalog.entry(for: id) else { return Theme.cyan }
        return entry.role.color
    }
}

/// Crisp 4-quadrant square glyph (`⊞`) with exact vertical/horizontal center crossbars.
private struct QuadrantGridGlyph: View {
    let color: Color
    let highlighted: Bool

    var body: some View {
        Canvas { ctx, size in
            let rect = CGRect(origin: .zero, size: size).insetBy(dx: 1.5, dy: 1.5)
            let strokeColor = highlighted ? Theme.ink : color
            ctx.fill(Path(rect), with: .color(color.opacity(highlighted ? 0.28 : 0.12)))
            ctx.stroke(Path(rect), with: .color(strokeColor.opacity(0.90)), lineWidth: 1.2)
            var cross = Path()
            cross.move(to: CGPoint(x: rect.midX, y: rect.minY))
            cross.addLine(to: CGPoint(x: rect.midX, y: rect.maxY))
            cross.move(to: CGPoint(x: rect.minX, y: rect.midY))
            cross.addLine(to: CGPoint(x: rect.maxX, y: rect.midY))
            ctx.stroke(cross, with: .color(strokeColor.opacity(0.85)), lineWidth: 1.0)
        }
        .frame(width: 15, height: 15)
        .contentShape(Rectangle())
    }
}

// MARK: - SI Table & Stress-Energy Matrix

private struct SIUnitTableView: View {
    let rows: [SIUnitRow]
    let settings: NotesSettings
    let activeSymbolID: String?
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("SYMBOL").frame(width: 68, alignment: .leading)
                Text("QUANTITY").frame(maxWidth: .infinity, alignment: .leading)
                Text("VALUE").frame(width: 96, alignment: .trailing)
                if settings.showBaseSIUnits {
                    Text("BASE SI UNITS").frame(width: 170, alignment: .trailing)
                }
            }
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .foregroundStyle(Theme.inkMuted)
            .padding(.horizontal, 10)
            .padding(.vertical, 7)

            ForEach(rows) { row in
                let selected = activeSymbolID == row.symbolID
                let tint = settings.colorCodeSymbols ? (SymbolCatalog.entry(for: row.symbolID)?.role.color ?? Theme.orange) : Theme.orange
                Button {
                    onPin(row.symbolID)
                } label: {
                    HStack {
                        MathText(row.latex, size: 13.5, color: selected ? Theme.ink : tint)
                            .frame(width: 68, alignment: .leading)
                        MathProse(row.quantity, size: 12, color: Theme.inkSecondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text(row.value)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(Theme.inkMuted)
                            .frame(width: 96, alignment: .trailing)
                        if settings.showBaseSIUnits {
                            MathText(row.baseUnitsLatex, size: 11.5, color: Theme.orange)
                                .frame(width: 170, alignment: .trailing)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(selected ? tint.opacity(0.14) : Color.clear)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { inside in onHover(inside ? row.symbolID : nil) }
                Divider().overlay(Theme.hairline)
            }
        }
        .background(Theme.well, in: RoundedRectangle(cornerRadius: 9))
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.hairline, lineWidth: 1))
    }
}

private struct StressEnergyMatrixView: View {
    let settings: NotesSettings
    let activeSymbolID: String?
    let onHover: (String?) -> Void
    let onPin: (String) -> Void

    private let grid: [[(symbolID: String, latex: String)]] = [
        [("u_edens", "u"), ("cp_mom", "c p_x"), ("cp_mom", "c p_y"), ("cp_mom", "c p_z")],
        [("S_flux", "S_x/c"), ("P_press", "P_x"), ("sigma_shear", #"\sigma_{xy}"#), ("sigma_shear", #"\sigma_{xz}"#)],
        [("S_flux", "S_y/c"), ("sigma_shear", #"\sigma_{yx}"#), ("P_press", "P_y"), ("sigma_shear", #"\sigma_{yz}"#)],
        [("S_flux", "S_z/c"), ("sigma_shear", #"\sigma_{zx}"#), ("sigma_shear", #"\sigma_{zy}"#), ("P_press", "P_z")]
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 12) {
                if let tm = SymbolCatalog.entry(for: "T_munu") {
                    SymbolTokenChip(
                        entry: tm,
                        latex: tm.latex,
                        size: 16,
                        settings: settings,
                        isHighlighted: activeSymbolID == "T_munu",
                        isPinned: false,
                        onHover: onHover,
                        onPin: onPin
                    )
                }
                MathText("=", size: 16, color: Theme.ink)

                VStack(spacing: 4) {
                    ForEach(0..<4, id: \.self) { r in
                        HStack(spacing: 4) {
                            ForEach(0..<4, id: \.self) { c in
                                stressEnergyCell(r: r, c: c)
                            }
                        }
                    }
                }
                .padding(8)
                .background(Theme.panel.opacity(0.7), in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.hairline, lineWidth: 1))

                if settings.showBaseSIUnits {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("ALL 16 ENTRIES")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundStyle(Theme.orange)
                        MathText(#"\mathrm{kg}\cdot\mathrm{m}^{-1}\cdot\mathrm{s}^{-2}"#, size: 12, color: Theme.orange)
                        MathProse(#"(Pascals $= \mathrm{J}/\mathrm{m}^3$)"#, size: 10.5, color: Theme.inkMuted)
                    }
                    .padding(8)
                    .background(Theme.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 7))
                }
            }
        }
        .padding(12)
        .background(Theme.well, in: RoundedRectangle(cornerRadius: 9))
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.hairline, lineWidth: 1))
    }

    private func stressEnergyCell(r: Int, c: Int) -> some View {
        let cell = grid[r][c]
        let hi = activeSymbolID == cell.symbolID
        let roleColor = SymbolCatalog.entry(for: cell.symbolID)?.role.color ?? Theme.total
        let tint = settings.colorCodeSymbols ? roleColor : Theme.cyan
        return Button {
            onPin(cell.symbolID)
        } label: {
            MathText(cell.latex, size: 13.5, color: hi ? Theme.ink : tint)
                .frame(width: 64, height: 32)
                .background(RoundedRectangle(cornerRadius: 6).fill(tint.opacity(hi ? 0.24 : 0.10)))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(tint.opacity(hi ? 0.85 : 0.26), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .onHover { inside in onHover(inside ? cell.symbolID : nil) }
    }
}

// MARK: - Massey-Style Right-Gutter Callout Inspector

private struct SymbolCalloutInspector: View {
    let entry: SymbolEntry?
    let isPinned: Bool
    let isHoveredPreview: Bool
    let settings: NotesSettings
    let onUnpin: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Text(isHoveredPreview ? "SYMBOL PREVIEW" : (isPinned ? "PINNED SYMBOL" : "CALLOUT INSPECTOR"))
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(Theme.inkMuted)
                Spacer()
                if let entry {
                    CopyButton(text: entry.copyableText(includePhysics: settings.showPhysicsJargon), label: "Copy")
                }
                if isPinned && !isHoveredPreview {
                    Button {
                        onUnpin()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "pin.slash")
                            Text("Unpin")
                        }
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(Theme.inkSecondary)
                    }
                    .buttonStyle(.plain)
                }
            }

            if let entry {
                let tint = settings.colorCodeSymbols ? entry.role.color : Theme.cyan
                let visibleFields = entry.fields.filter {
                    settings.showPhysicsJargon || !$0.field.localizedCaseInsensitiveContains("physics")
                }

                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        HStack(alignment: .center, spacing: 12) {
                            MathText(entry.latex, size: 22, color: tint)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(tint.opacity(0.14), in: RoundedRectangle(cornerRadius: 9))
                                .overlay(RoundedRectangle(cornerRadius: 9).stroke(tint.opacity(0.45), lineWidth: 1))

                            VStack(alignment: .leading, spacing: 4) {
                                Text(entry.role.rawValue.uppercased())
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(tint)
                                MathProse(entry.title, size: 15, color: Theme.ink, weight: .bold)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }

                        MathProse(entry.summary, size: 13, color: Theme.inkSecondary)
                            .lineSpacing(3.5)

                        if settings.showBaseSIUnits, let units = entry.units {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("BASE SI UNITS")
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(Theme.orange)
                                MathProse(units, size: 12.5, color: Theme.orange, weight: .semibold)
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Theme.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.orange.opacity(0.30), lineWidth: 1))
                        }

                        if !visibleFields.isEmpty {
                            VStack(alignment: .leading, spacing: 8) {
                                Text("WHAT DIFFERENT FIELDS CALL IT")
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(Theme.inkMuted)

                                ForEach(visibleFields) { alias in
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(alias.field)
                                            .font(.system(size: 10.5, weight: .bold))
                                            .foregroundStyle(tint)
                                        MathProse(alias.name, size: 12.5, color: Theme.inkSecondary)
                                    }
                                    .padding(8)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(Theme.well, in: RoundedRectangle(cornerRadius: 7))
                                }
                            }
                        }

                        if let gotcha = entry.gotcha {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("KEY GOTCHA / INTUITION")
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(Theme.gold)
                                MathProse(gotcha, size: 12.5, color: Theme.ink)
                                    .lineSpacing(3)
                            }
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Theme.gold.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.gold.opacity(0.32), lineWidth: 1))
                        }
                    }
                    .textSelection(.enabled)
                }
            } else {
                Spacer()
                VStack(spacing: 8) {
                    Image(systemName: "cursorarrow.click.2")
                        .font(.system(size: 24))
                        .foregroundStyle(Theme.inkMuted)
                    Text("Hover or click any highlighted symbol, matrix cell, or SI row to see what it means across fields.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Theme.inkMuted)
                        .multilineTextAlignment(.center)
                }
                .padding(.horizontal, 16)
                Spacer()
            }
        }
        .padding(14)
        .frame(width: 320)
        .background(Theme.sidebar)
        .overlay(alignment: .leading) { Rectangle().fill(Theme.hairline).frame(width: 1) }
    }
}

// MARK: - Clipboard & Copy Button

enum Copyboard {
    static func write(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }
}

struct CopyButton: View {
    let text: String
    var label: String = "Copy"
    @State private var copied = false

    var body: some View {
        Button {
            Copyboard.write(text)
            copied = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                copied = false
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 10, weight: .semibold))
                Text(copied ? "Copied" : label)
                    .font(.system(size: 10, weight: .semibold))
            }
            .foregroundStyle(copied ? Theme.total : Theme.inkMuted)
            .padding(.horizontal, 7)
            .padding(.vertical, 3.5)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(copied ? Theme.total.opacity(0.14) : Theme.subtleFill)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(copied ? Theme.total.opacity(0.45) : Theme.hairline, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .help("Copy to clipboard")
    }
}

// MARK: - Wrapping Flow Layout

private struct WrappingFlowLayout: Layout {
    var spacing: CGFloat = 6
    var lineSpacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? 700
        return arrange(maxWidth: maxWidth, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let result = arrange(maxWidth: bounds.width, subviews: subviews)
        for (index, subview) in subviews.enumerated() where index < result.frames.count {
            let f = result.frames[index]
            subview.place(
                at: CGPoint(x: bounds.minX + f.origin.x, y: bounds.minY + f.origin.y),
                proposal: ProposedViewSize(f.size)
            )
        }
    }

    private func arrange(maxWidth: CGFloat, subviews: Subviews) -> (size: CGSize, frames: [CGRect]) {
        var rows: [[(index: Int, size: CGSize)]] = [[]]
        var rowWidth: CGFloat = 0

        for (index, subview) in subviews.enumerated() {
            let sz = subview.sizeThatFits(.unspecified)
            if !rows[rows.count - 1].isEmpty && rowWidth + spacing + sz.width > maxWidth {
                rows.append([(index, sz)])
                rowWidth = sz.width
            } else {
                rowWidth += (rows[rows.count - 1].isEmpty ? 0 : spacing) + sz.width
                rows[rows.count - 1].append((index, sz))
            }
        }

        var frames = Array(repeating: CGRect.zero, count: subviews.count)
        var y: CGFloat = 0
        var totalWidth: CGFloat = 0

        for row in rows where !row.isEmpty {
            let rowHeight = row.map(\.size.height).max() ?? 0
            var x: CGFloat = 0
            for item in row {
                let centeredY = y + (rowHeight - item.size.height) * 0.5
                frames[item.index] = CGRect(origin: CGPoint(x: x, y: centeredY), size: item.size)
                x += item.size.width + spacing
            }
            totalWidth = max(totalWidth, x - spacing)
            y += rowHeight + lineSpacing
        }

        return (CGSize(width: totalWidth, height: max(0, y - lineSpacing)), frames)
    }
}
