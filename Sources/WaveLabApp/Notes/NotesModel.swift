import Foundation
import SwiftUI

/// Visual role of a mathematical symbol for optional color-coding.
enum SymbolRole: String, CaseIterable, Identifiable {
    case vector = "Vector / State"
    case matrix = "Matrix / Operator"
    case dimension = "Dimension / Index"
    case constant = "Constant / Unit"
    case geometry = "Geometry / Field"
    case measure = "Measure / Probability"
    case operation = "Operation / Relation"

    var id: String { rawValue }

    var color: Color {
        switch self {
        case .vector: return Theme.cyan
        case .matrix: return Theme.expansion
        case .dimension: return Theme.gold
        case .constant: return Theme.orange
        case .geometry: return Theme.total
        case .measure: return Theme.measurePink
        case .operation: return Theme.operationSlate
        }
    }
}

/// Cross-field name for a symbol (e.g., Linear Algebra vs. ML vs. Operator Theory vs. Physics).
struct FieldAlias: Identifiable, Hashable {
    let id: String
    let field: String
    let name: String

    init(_ field: String, _ name: String) {
        self.id = "\(field):\(name)"
        self.field = field
        self.name = name
    }
}

/// Metadata shown in the Massey-style right-hand callout panel when hovering or clicking a symbol.
struct SymbolEntry: Identifiable, Hashable {
    let id: String
    let latex: String
    let title: String
    let role: SymbolRole
    let summary: String
    let fields: [FieldAlias]
    let units: String?
    let gotcha: String?

    init(
        id: String,
        latex: String,
        title: String,
        role: SymbolRole,
        summary: String,
        fields: [FieldAlias] = [],
        units: String? = nil,
        gotcha: String? = nil
    ) {
        self.id = id
        self.latex = latex
        self.title = title
        self.role = role
        self.summary = summary
        self.fields = fields
        self.units = units
        self.gotcha = gotcha
    }
}

/// One composable piece of an interactive equation.
enum EquationPiece: Identifiable {
    case sym(id: String, symbolID: String, latexOverride: String? = nil)
    case plain(id: String, latex: String)
    case text(id: String, string: String)
    case matrixSpace(
        id: String,
        fieldSymbolID: String,
        fieldLatex: String,
        rowsSymbolID: String,
        rowsLatex: String,
        colsSymbolID: String,
        colsLatex: String
    )
    case unitTag(id: String, latex: String)

    var id: String {
        switch self {
        case .sym(let id, _, _),
             .plain(let id, _),
             .text(let id, _),
             .matrixSpace(let id, _, _, _, _, _, _),
             .unitTag(let id, _):
            return id
        }
    }

    static func s(_ symbolID: String, _ latexOverride: String? = nil, key: String = UUID().uuidString) -> EquationPiece {
        .sym(id: "\(symbolID)-\(key)", symbolID: symbolID, latexOverride: latexOverride)
    }

    static func p(_ latex: String, key: String = UUID().uuidString) -> EquationPiece {
        .plain(id: "p-\(key)", latex: latex)
    }

    static func t(_ string: String, key: String = UUID().uuidString) -> EquationPiece {
        .text(id: "t-\(key)", string: string)
    }

    static func mat(
        field: String = "C_field",
        fieldLatex: String = #"\mathbb{C}"#,
        rows: String = "m_rows",
        rowsLatex: String = "m",
        cols: String = "n_cols",
        colsLatex: String = "n",
        key: String = UUID().uuidString
    ) -> EquationPiece {
        .matrixSpace(
            id: "mat-\(key)",
            fieldSymbolID: field,
            fieldLatex: fieldLatex,
            rowsSymbolID: rows,
            rowsLatex: rowsLatex,
            colsSymbolID: cols,
            colsLatex: colsLatex
        )
    }

    static func unit(_ latex: String, key: String = UUID().uuidString) -> EquationPiece {
        .unitTag(id: "u-\(key)", latex: latex)
    }
}

struct InteractiveEquation: Identifiable {
    let id: String
    let label: String?
    let pieces: [EquationPiece]
    let caption: String?

    init(id: String, label: String? = nil, pieces: [EquationPiece], caption: String? = nil) {
        self.id = id
        self.label = label
        self.pieces = pieces
        self.caption = caption
    }
}

struct SIUnitRow: Identifiable {
    let id: String
    let symbolID: String
    let latex: String
    let quantity: String
    let value: String
    let baseUnitsLatex: String
}

/// Standalone, Wolfram-style interactive mathematical demonstration primitives.
/// Construct programmatically or parse from `@widget <name>(key=val, ...)` shorthand.
enum MathWidgetSpec: Hashable {
    case svdEllipsoid(a11: Double = 1.6, a12: Double = 0.5, a21: Double = -0.3, a22: Double = 0.9, showBTB: Bool = true)
    case psdGram(g11: Double = 1.0, g12: Double = -0.8, g22: Double = 1.0)
    case outerProduct(u1: Double = 2.0, u2: Double = 3.0, v1: Double = 5.0, v2: Double = 7.0)
    case divergenceField(mass: Double = 1.0)
    case packingBound(capacityC: Double = 1000.0, bitsK: Double = 10.0)

    /// Parses a single-line shorthand directive such as:
    /// `@widget svd-ellipsoid(a11=1.6, a12=0.5, a21=-0.3, a22=0.9)`
    static func parse(_ directive: String) -> MathWidgetSpec? {
        let trimmed = directive.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("@widget ") else { return nil }
        let body = String(trimmed.dropFirst("@widget ".count)).trimmingCharacters(in: .whitespaces)

        let name: String
        var params: [String: String] = [:]
        if let open = body.firstIndex(of: "("), let close = body.lastIndex(of: ")"), open < close {
            name = String(body[..<open]).trimmingCharacters(in: .whitespaces)
            let argString = body[body.index(after: open)..<close]
            for part in argString.split(separator: ",") {
                let kv = part.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
                if kv.count == 2 { params[kv[0]] = kv[1] }
            }
        } else {
            name = body
        }

        func num(_ key: String, _ fallback: Double) -> Double {
            params[key].flatMap(Double.init) ?? fallback
        }
        func flag(_ key: String, _ fallback: Bool) -> Bool {
            guard let v = params[key]?.lowercased() else { return fallback }
            if ["true", "1", "yes"].contains(v) { return true }
            if ["false", "0", "no"].contains(v) { return false }
            return fallback
        }

        switch name {
        case "svd-ellipsoid", "ellipsoid", "svd":
            return .svdEllipsoid(
                a11: num("a11", 1.6), a12: num("a12", 0.5),
                a21: num("a21", -0.3), a22: num("a22", 0.9),
                showBTB: flag("showBTB", true)
            )
        case "psd-gram", "gram", "psd", "ghost":
            return .psdGram(g11: num("g11", 1.0), g12: num("g12", -0.8), g22: num("g22", 1.0))
        case "outer-product", "outer":
            return .outerProduct(u1: num("u1", 2.0), u2: num("u2", 3.0), v1: num("v1", 5.0), v2: num("v2", 7.0))
        case "divergence-field", "divergence", "flux":
            return .divergenceField(mass: num("mass", 1.0))
        case "packing-bound", "packing":
            return .packingBound(capacityC: num("C", num("capacityC", 1000.0)), bitsK: num("k", num("bitsK", 10.0)))
        default:
            return nil
        }
    }
}

enum NoteBlock: Identifiable {
    case prose(id: String, text: String)
    case bullets(id: String, items: [String])
    case equation(InteractiveEquation)
    case callout(id: String, title: String, accent: SymbolRole, text: String)
    case siTable(id: String, rows: [SIUnitRow])
    case stressEnergyMatrix(id: String)
    case widget(id: String, spec: MathWidgetSpec)

    /// Builds a `.widget` block directly from a `@widget ...` shorthand line.
    static func directive(_ id: String, _ line: String) -> NoteBlock? {
        guard let spec = MathWidgetSpec.parse(line) else { return nil }
        return .widget(id: id, spec: spec)
    }

    var id: String {
        switch self {
        case .prose(let id, _),
             .bullets(let id, _),
             .callout(let id, _, _, _),
             .siTable(let id, _),
             .stressEnergyMatrix(let id),
             .widget(let id, _):
            return id
        case .equation(let eq):
            return eq.id
        }
    }
}

struct NoteCard: Identifiable {
    let id: String
    let title: String
    let subtitle: String?
    let blocks: [NoteBlock]
}

struct NoteChapter: Identifiable {
    let id: String
    let title: String
    let icon: String
    let summary: String
    let cards: [NoteCard]
}

/// User-facing notation & rendering toggles inside the Notes workspace.
@MainActor
@Observable
final class NotesSettings {
    /// Toggle between standard `m × n` superscript and York's centered box-grid notation.
    var useBoxMatrixNotation = true
    /// Color-code interactive equation tokens by mathematical role.
    var colorCodeSymbols = true
    /// Display broken-down base SI unit badges next to physical formulas.
    var showBaseSIUnits = true
    /// Show physics-jargon aliases alongside plain linear-algebra / measure-theory names.
    var showPhysicsJargon = true
}
