import Foundation
import SwiftUI

/// Dispatcher for standalone, Wolfram-style interactive math widgets embedded in Notes.
struct MathWidgetView: View {
    let spec: MathWidgetSpec

    var body: some View {
        switch spec {
        case .svdEllipsoid(let a11, let a12, let a21, let a22, let showBTB):
            SVDEllipsoidWidget(a11: a11, a12: a12, a21: a21, a22: a22, showBTB: showBTB)
        case .psdGram(let g11, let g12, let g22):
            PSDGramWidget(g11: g11, g12: g12, g22: g22)
        case .outerProduct(let u1, let u2, let v1, let v2):
            OuterProductWidget(u1: u1, u2: u2, v1: v1, v2: v2)
        case .divergenceField(let mass):
            DivergenceFieldWidget(mass: mass)
        case .packingBound(let capacityC, let bitsK):
            PackingBoundWidget(capacityC: capacityC, bitsK: bitsK)
        }
    }
}

// MARK: - Analytic 2x2 Linear Algebra Helper

private struct Symmetric2x2Eigen {
    let lambda1: Double
    let lambda2: Double
    let v1: CGPoint
    let v2: CGPoint

    /// Exact eigendecomposition of symmetric 2x2 matrix [[p, q], [q, r]] with lambda1 >= lambda2.
    init(p: Double, q: Double, r: Double) {
        let halfTrace = 0.5 * (p + r)
        let halfDiff = 0.5 * (p - r)
        let disc = hypot(halfDiff, q)
        self.lambda1 = halfTrace + disc
        self.lambda2 = halfTrace - disc
        let phi = disc > 1e-12 ? 0.5 * atan2(q, halfDiff) : 0.0
        self.v1 = CGPoint(x: cos(phi), y: sin(phi))
        self.v2 = CGPoint(x: -sin(phi), y: cos(phi))
    }
}

// MARK: - 1. SVD Ellipsoid, Operator/Nuclear Norms & B*B Explorer

struct SVDEllipsoidWidget: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var a11: Double
    @State private var a12: Double
    @State private var a21: Double
    @State private var a22: Double
    @State private var theta: Double = 0.75
    @State private var showBTB: Bool

    init(a11: Double = 1.6, a12: Double = 0.5, a21: Double = -0.3, a22: Double = 0.9, showBTB: Bool = true) {
        _a11 = State(initialValue: a11)
        _a12 = State(initialValue: a12)
        _a21 = State(initialValue: a21)
        _a22 = State(initialValue: a22)
        _showBTB = State(initialValue: showBTB)
    }

    private var btb: (p: Double, q: Double, r: Double) {
        (a11 * a11 + a21 * a21, a11 * a12 + a21 * a22, a12 * a12 + a22 * a22)
    }

    private var svd: (sigma1: Double, sigma2: Double, axis1: CGPoint, axis2: CGPoint, eig: Symmetric2x2Eigen) {
        let m = btb
        let eig = Symmetric2x2Eigen(p: m.p, q: m.q, r: m.r)
        let s1 = sqrt(max(0, eig.lambda1))
        let s2 = sqrt(max(0, eig.lambda2))
        let ax1 = map(eig.v1)
        let ax2 = map(eig.v2)
        return (s1, s2, ax1, ax2, eig)
    }

    private func map(_ p: CGPoint) -> CGPoint {
        CGPoint(x: a11 * p.x + a12 * p.y, y: a21 * p.x + a22 * p.y)
    }

    var body: some View {
        let info = svd
        let m = btb
        let testVec = CGPoint(x: cos(theta), y: sin(theta))
        let mappedVec = map(testVec)
        let fNorm = hypot(info.sigma1, info.sigma2)
        let nucNorm = info.sigma1 + info.sigma2
        let det = a11 * a22 - a12 * a21
        let scheme = colorScheme

        WidgetFrame(
            badge: "INTERACTIVE SVD & NORMS",
            title: #"Unit Circle $\to$ Ellipsoid $\{B v : \|v\|_2 = 1\}$ & $B^* B$"#,
            accent: Theme.cyan,
            copyText: String(format: "@widget svd-ellipsoid(a11=%.2f, a12=%.2f, a21=%.2f, a22=%.2f)", a11, a12, a21, a22)
        ) {
            HStack(spacing: 6) {
                presetBtn("Default") { a11 = 1.6; a12 = 0.5; a21 = -0.3; a22 = 0.9 }
                presetBtn("Shear") { a11 = 1.2; a12 = 1.3; a21 = 0.0; a22 = 1.0 }
                presetBtn("Rotation") { a11 = 0.707; a12 = -0.707; a21 = 0.707; a22 = 0.707 }
                presetBtn("Rank-1") { a11 = 1.2; a12 = 0.8; a21 = 0.6; a22 = 0.4 }
                Spacer()
                Button {
                    showBTB.toggle()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: showBTB ? "eye.fill" : "eye")
                        Text("Show B*B")
                    }
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(showBTB ? Theme.ink : Theme.expansion)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(Theme.expansion.opacity(showBTB ? 0.26 : 0.12), in: Capsule())
                    .overlay(Capsule().stroke(Theme.expansion.opacity(0.65), lineWidth: 1))
                }
                .buttonStyle(.plain)
            }
        } body: {
            HStack(alignment: .top, spacing: 14) {
                let _ = scheme
                CartesianPlotCanvas(range: 3.0) { ctx, origin, scale in
                    func pt(_ p: CGPoint) -> CGPoint {
                        CGPoint(x: origin.x + p.x * scale, y: origin.y - p.y * scale)
                    }

                    var unitCircle = Path()
                    for i in 0...120 {
                        let ang = Double(i) * (2.0 * .pi / 120.0)
                        let cp = pt(CGPoint(x: cos(ang), y: sin(ang)))
                        if i == 0 { unitCircle.move(to: cp) } else { unitCircle.addLine(to: cp) }
                    }
                    ctx.stroke(unitCircle, with: .color(Theme.inkMuted), style: StrokeStyle(lineWidth: 1.2, dash: [4, 4]))

                    var ellipsoid = Path()
                    for i in 0...140 {
                        let ang = Double(i) * (2.0 * .pi / 140.0)
                        let cp = pt(map(CGPoint(x: cos(ang), y: sin(ang))))
                        if i == 0 { ellipsoid.move(to: cp) } else { ellipsoid.addLine(to: cp) }
                    }
                    ctx.fill(ellipsoid, with: .color(Theme.cyan.opacity(0.12)))
                    ctx.stroke(ellipsoid, with: .color(Theme.cyan), lineWidth: 2.0)

                    drawArrow(ctx: ctx, from: origin, to: pt(info.axis1), color: Theme.cyan, width: 2.2)
                    drawArrow(ctx: ctx, from: origin, to: pt(info.axis2), color: Theme.gold, width: 2.2)

                    drawArrow(ctx: ctx, from: origin, to: pt(testVec), color: Theme.inkSecondary, width: 1.4, dashed: true)
                    drawArrow(ctx: ctx, from: origin, to: pt(mappedVec), color: Theme.orange, width: 2.2)
                }
                .frame(width: 245, height: 245)

                VStack(alignment: .leading, spacing: 9) {
                    VStack(spacing: 6) {
                        HStack(spacing: 8) {
                            WidgetSlider(label: "B₁₁", value: $a11, range: -2.2...2.2, color: Theme.cyan)
                            WidgetSlider(label: "B₁₂", value: $a12, range: -2.2...2.2, color: Theme.cyan)
                        }
                        HStack(spacing: 8) {
                            WidgetSlider(label: "B₂₁", value: $a21, range: -2.2...2.2, color: Theme.cyan)
                            WidgetSlider(label: "B₂₂", value: $a22, range: -2.2...2.2, color: Theme.cyan)
                        }
                        WidgetSlider(label: "Probe angle θ", value: $theta, range: 0...(2 * .pi), color: Theme.orange, format: "%.2f rad")
                    }

                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 6) {
                        ReadoutTile(title: "‖B‖_op = σ₁", value: String(format: "%.3f", info.sigma1), color: Theme.cyan)
                        ReadoutTile(title: "σ₂ (minor axis)", value: String(format: "%.3f", info.sigma2), color: Theme.gold)
                        ReadoutTile(title: "‖B‖₁ = σ₁ + σ₂", value: String(format: "%.3f", nucNorm), color: Theme.total)
                        ReadoutTile(title: "‖B‖₂  |  det(B)", value: String(format: "%.2f | %+.2f", fNorm, det), color: Theme.orange)
                    }

                    if showBTB {
                        VStack(alignment: .leading, spacing: 4) {
                            MathProse(#"Positive semidefinite $B^* B$ (eigenvalues $\sigma_k^2 \ge 0$)"#, size: 10.5, color: Theme.expansion, weight: .bold)
                            HStack(spacing: 12) {
                                Matrix2x2Box(a: m.p, b: m.q, c: m.q, d: m.r, color: Theme.expansion)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(String(format: "λ₁ = σ₁² = %.3f", max(0, info.eig.lambda1)))
                                    Text(String(format: "λ₂ = σ₂² = %.3f", max(0, info.eig.lambda2)))
                                    Text(String(format: "‖Bv(θ)‖ = %.3f ≤ %.3f", hypot(mappedVec.x, mappedVec.y), info.sigma1))
                                        .foregroundStyle(Theme.orange)
                                }
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(Theme.inkSecondary)
                            }
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Theme.expansion.opacity(0.10), in: RoundedRectangle(cornerRadius: 7))
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Theme.expansion.opacity(0.32), lineWidth: 1))
                    }
                }
            }
        }
    }

    private func presetBtn(_ title: String, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .font(.system(size: 10.5, weight: .semibold))
            .foregroundStyle(Theme.inkSecondary)
            .padding(.horizontal, 8)
            .padding(.vertical, 3.5)
            .background(Theme.subtleFill, in: Capsule())
            .overlay(Capsule().stroke(Theme.hairline, lineWidth: 1))
            .buttonStyle(.plain)
    }
}

// MARK: - 2. PSD Gram Matrix & "Ghost" Negative-Eigenvalue Visualizer

struct PSDGramWidget: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var g11: Double
    @State private var g12: Double
    @State private var g22: Double

    init(g11: Double = 1.0, g12: Double = -0.8, g22: Double = 1.0) {
        _g11 = State(initialValue: g11)
        _g12 = State(initialValue: g12)
        _g22 = State(initialValue: g22)
    }

    var body: some View {
        let eig = Symmetric2x2Eigen(p: g11, q: g12, r: g22)
        let isPSD = eig.lambda2 >= -1e-9
        let scheme = colorScheme

        WidgetFrame(
            badge: "HERMITIAN vs PSD (\"GHOST\" DETECTOR)",
            title: #"Quadratic Form $v^* G v$ on the Unit Circle"#,
            accent: isPSD ? Theme.total : Theme.unstable,
            copyText: String(format: "@widget psd-gram(g11=%.2f, g12=%.2f, g22=%.2f)", g11, g12, g22)
        ) {
            HStack(spacing: 6) {
                preset("Neg Corr (-0.8) → PSD") { g11 = 1.0; g12 = -0.8; g22 = 1.0 }
                preset("Too Correlated (-1.3) → Ghost") { g11 = 1.0; g12 = -1.3; g22 = 1.0 }
                preset("diag(1, -1.5) → Ghost") { g11 = 1.0; g12 = 0.0; g22 = -1.5 }
                Spacer()
                Text(isPSD ? "G ⪰ 0 · GHOST-FREE" : "INDEFINITE · NEGATIVE EIG")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(isPSD ? Theme.total : Theme.unstable)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background((isPSD ? Theme.total : Theme.unstable).opacity(0.15), in: Capsule())
            }
        } body: {
            HStack(alignment: .top, spacing: 14) {
                let _ = scheme
                CartesianPlotCanvas(range: 2.8) { ctx, origin, scale in
                    func pt(_ p: CGPoint) -> CGPoint {
                        CGPoint(x: origin.x + p.x * scale, y: origin.y - p.y * scale)
                    }

                    let steps = 180
                    for i in 0..<steps {
                        let t0 = Double(i) * (2.0 * .pi / Double(steps))
                        let t1 = Double(i + 1) * (2.0 * .pi / Double(steps))
                        let q0 = g11 * cos(t0) * cos(t0) + 2 * g12 * cos(t0) * sin(t0) + g22 * sin(t0) * sin(t0)
                        let q1 = g11 * cos(t1) * cos(t1) + 2 * g12 * cos(t1) * sin(t1) + g22 * sin(t1) * sin(t1)
                        let r0 = min(2.6, abs(q0))
                        let r1 = min(2.6, abs(q1))
                        let p0 = pt(CGPoint(x: r0 * cos(t0), y: r0 * sin(t0)))
                        let p1 = pt(CGPoint(x: r1 * cos(t1), y: r1 * sin(t1)))
                        var seg = Path()
                        seg.move(to: origin)
                        seg.addLine(to: p0)
                        seg.addLine(to: p1)
                        seg.closeSubpath()
                        let c = (0.5 * (q0 + q1)) >= 0 ? Theme.total : Theme.unstable
                        ctx.fill(seg, with: .color(c.opacity(0.18)))
                        var rim = Path()
                        rim.move(to: p0)
                        rim.addLine(to: p1)
                        ctx.stroke(rim, with: .color(c), lineWidth: 2.0)
                    }

                    let a1 = min(2.4, abs(eig.lambda1))
                    let a2 = min(2.4, abs(eig.lambda2))
                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: a1 * eig.v1.x, y: a1 * eig.v1.y)),
                              color: eig.lambda1 >= 0 ? Theme.total : Theme.unstable, width: 2.0)
                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: a2 * eig.v2.x, y: a2 * eig.v2.y)),
                              color: eig.lambda2 >= 0 ? Theme.total : Theme.unstable, width: 2.0)
                }
                .frame(width: 220, height: 220)

                VStack(alignment: .leading, spacing: 9) {
                    WidgetSlider(label: "G₁₁ (diagonal)", value: $g11, range: -2.0...2.0, color: Theme.cyan)
                    WidgetSlider(label: "G₁₂ = G₂₁ (off-diagonal)", value: $g12, range: -2.0...2.0, color: Theme.gold)
                    WidgetSlider(label: "G₂₂ (diagonal)", value: $g22, range: -2.0...2.0, color: Theme.cyan)

                    HStack(spacing: 10) {
                        Matrix2x2Box(a: g11, b: g12, c: g12, d: g22, color: isPSD ? Theme.total : Theme.unstable)
                        VStack(alignment: .leading, spacing: 4) {
                            ReadoutTile(title: "λ₁ (max eig)", value: String(format: "%+.3f", eig.lambda1), color: eig.lambda1 >= 0 ? Theme.total : Theme.unstable)
                            ReadoutTile(title: "λ₂ (min eig)", value: String(format: "%+.3f", eig.lambda2), color: eig.lambda2 >= 0 ? Theme.total : Theme.unstable)
                        }
                    }

                    MathProse(#"Green = directions with $v^* G v \ge 0$. Red lobes = "ghost" directions where $v^* G v < 0$."#, size: 11.5, color: Theme.inkMuted)
                }
            }
        }
    }

    private func preset(_ title: String, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(Theme.inkSecondary)
            .padding(.horizontal, 8)
            .padding(.vertical, 3.5)
            .background(Theme.subtleFill, in: Capsule())
            .overlay(Capsule().stroke(Theme.hairline, lineWidth: 1))
            .buttonStyle(.plain)
    }
}

// MARK: - 3. Inner Product (u* v) vs Rank-1 Outer Product (u v*)

struct OuterProductWidget: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var u1: Double
    @State private var u2: Double
    @State private var v1: Double
    @State private var v2: Double

    init(u1: Double = 2.0, u2: Double = 3.0, v1: Double = 5.0, v2: Double = 7.0) {
        _u1 = State(initialValue: u1)
        _u2 = State(initialValue: u2)
        _v1 = State(initialValue: v1)
        _v2 = State(initialValue: v2)
    }

    var body: some View {
        let dot = u1 * v1 + u2 * v2
        let m11 = u1 * v1, m12 = u1 * v2
        let m21 = u2 * v1, m22 = u2 * v2
        let maxAbs = max(2.0, abs(m11), abs(m12), abs(m21), abs(m22))
        let scheme = colorScheme

        WidgetFrame(
            badge: "SCALAR vs RANK-1 MATRIX",
            title: #"Inner Product $u^* v$ vs. Outer Product $u v^*$"#,
            accent: Theme.expansion,
            copyText: String(format: "@widget outer-product(u1=%.2f, u2=%.2f, v1=%.2f, v2=%.2f)", u1, u2, v1, v2)
        ) {
            EmptyView()
        } body: {
            HStack(alignment: .top, spacing: 14) {
                let _ = scheme
                CartesianPlotCanvas(range: maxAbs * 1.15) { ctx, origin, scale in
                    func pt(_ p: CGPoint) -> CGPoint {
                        CGPoint(x: origin.x + p.x * scale, y: origin.y - p.y * scale)
                    }

                    let uLen = hypot(u1, u2)
                    if uLen > 1e-6 {
                        let ux = u1 / uLen, uy = u2 / uLen
                        let span = maxAbs * 1.15
                        var line = Path()
                        line.move(to: pt(CGPoint(x: -span * ux, y: -span * uy)))
                        line.addLine(to: pt(CGPoint(x: span * ux, y: span * uy)))
                        ctx.stroke(line, with: .color(Theme.expansion.opacity(0.65)), style: StrokeStyle(lineWidth: 2, dash: [5, 4]))
                    }

                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: m11, y: m21)), color: Theme.expansion, width: 2.2)
                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: m12, y: m22)), color: Theme.gold, width: 1.8)
                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: u1, y: u2)), color: Theme.cyan, width: 2.4)
                    drawArrow(ctx: ctx, from: origin, to: pt(CGPoint(x: v1, y: v2)), color: Theme.orange, width: 2.0)
                }
                .frame(width: 210, height: 210)

                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        WidgetSlider(label: "u₁", value: $u1, range: -4...4, color: Theme.cyan)
                        WidgetSlider(label: "u₂", value: $u2, range: -4...4, color: Theme.cyan)
                    }
                    HStack(spacing: 8) {
                        WidgetSlider(label: "v₁", value: $v1, range: -8...8, color: Theme.orange)
                        WidgetSlider(label: "v₂", value: $v2, range: -8...8, color: Theme.orange)
                    }

                    HStack(spacing: 10) {
                        ReadoutTile(title: "Inner u*v (1×1 scalar)", value: String(format: "%.2f", dot), color: Theme.cyan)
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Outer uv* (2×2 rank 1)")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(Theme.expansion)
                            Matrix2x2Box(a: m11, b: m12, c: m21, d: m22, color: Theme.expansion)
                        }
                    }

                    MathProse(#"Notice column $1 = v_1 u$ and column $2 = v_2 u$ both lie on the dashed line spanned by $u$, so rank is always $1$."#, size: 11.5, color: Theme.inkMuted)
                }
            }
        }
    }
}

// MARK: - 4. Gravitational Flux Divergence Field

struct DivergenceFieldWidget: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var mass: Double

    init(mass: Double = 1.0) {
        _mass = State(initialValue: mass)
    }

    var body: some View {
        let inward = mass >= 0
        let scheme = colorScheme

        WidgetFrame(
            badge: "VECTOR CALCULUS FLUX",
            title: #"Gauss's Law Field $\mathbf{g}(\mathbf{r})$ & Net Divergence"#,
            accent: Theme.total,
            copyText: String(format: "@widget divergence-field(mass=%.2f)", mass)
        ) {
            Text(abs(mass) < 0.02 ? "∇·g = 0 (empty)" : (inward ? "∇·g < 0 (inward pull)" : "∇·g > 0 (outward push)"))
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(inward ? Theme.cyan : Theme.unstable)
                .padding(.horizontal, 8)
                .padding(.vertical, 3.5)
                .background((inward ? Theme.cyan : Theme.unstable).opacity(0.14), in: Capsule())
        } body: {
            HStack(spacing: 14) {
                let _ = scheme
                CartesianPlotCanvas(range: 2.5) { ctx, origin, scale in
                    func pt(_ p: CGPoint) -> CGPoint {
                        CGPoint(x: origin.x + p.x * scale, y: origin.y - p.y * scale)
                    }

                    let ballRect = CGRect(x: origin.x - 0.7 * scale, y: origin.y - 0.7 * scale, width: 1.4 * scale, height: 1.4 * scale)
                    ctx.fill(Path(ellipseIn: ballRect), with: .color((inward ? Theme.cyan : Theme.unstable).opacity(abs(mass) * 0.14)))
                    ctx.stroke(Path(ellipseIn: ballRect), with: .color(Theme.gold.opacity(0.80)), style: StrokeStyle(lineWidth: 1.4, dash: [4, 4]))

                    let coords = [-2.0, -1.3, -0.65, 0.65, 1.3, 2.0]
                    for x in coords {
                        for y in coords {
                            let r2 = x * x + y * y
                            if r2 < 0.25 { continue }
                            let r = sqrt(r2)
                            let strength = min(0.45, 0.32 * abs(mass) / max(0.55, r))
                            let dirSign = mass >= 0 ? -1.0 : 1.0
                            let dx = dirSign * (x / r) * strength
                            let dy = dirSign * (y / r) * strength
                            drawArrow(
                                ctx: ctx,
                                from: pt(CGPoint(x: x, y: y)),
                                to: pt(CGPoint(x: x + dx, y: y + dy)),
                                color: inward ? Theme.cyan : Theme.unstable,
                                width: 1.4
                            )
                        }
                    }
                }
                .frame(width: 195, height: 195)

                VStack(alignment: .leading, spacing: 10) {
                    WidgetSlider(label: "Mass M inside Ball(R)", value: $mass, range: -2.0...2.0, color: Theme.gold)
                    ReadoutTile(title: "Outward Flux Sign", value: String(format: "M = %+.2f  →  ∇·g ∝ %+.2f", mass, -mass), color: inward ? Theme.cyan : Theme.unstable)
                    MathProse(#"Positive mass pulls every arrow inward across the dashed gold boundary, making net outward flux negative: $\nabla\cdot\mathbf{g} = -4\pi G_N \rho$."#, size: 11.5, color: Theme.inkMuted)
                }
            }
        }
    }
}

// MARK: - 5. Bessel Packing Bound q <= C / sqrt(2^k)

struct PackingBoundWidget: View {
    @Environment(\.colorScheme) private var colorScheme
    @State private var log10C: Double
    @State private var bitsK: Double

    init(capacityC: Double = 1000.0, bitsK: Double = 10.0) {
        _log10C = State(initialValue: max(1.0, log10(max(10.0, capacityC))))
        _bitsK = State(initialValue: bitsK)
    }

    var body: some View {
        let cap = pow(10.0, log10C)
        let log10Q = min(0.0, log10C - 0.5 * bitsK * log10(2.0))
        let qBound = pow(10.0, log10Q)
        let crashBits = 2.0 * log10C / log10(2.0)
        let currentLogC = log10C
        let currentBits = bitsK
        let scheme = colorScheme

        WidgetFrame(
            badge: "BESSEL PACKING CEILING",
            title: #"Exponential Decay of Fidelity $q \le C / \sqrt{2^k}$"#,
            accent: Theme.gold,
            copyText: String(format: "@widget packing-bound(C=%.1f, k=%.0f)", cap, bitsK)
        ) {
            EmptyView()
        } body: {
            HStack(alignment: .top, spacing: 14) {
                let _ = scheme
                Canvas { ctx, size in
                    let pad: CGFloat = 24
                    let w = size.width - 2 * pad
                    let h = size.height - 2 * pad

                    var axes = Path()
                    axes.move(to: CGPoint(x: pad, y: pad))
                    axes.addLine(to: CGPoint(x: pad, y: pad + h))
                    axes.addLine(to: CGPoint(x: pad + w, y: pad + h))
                    ctx.stroke(axes, with: .color(Theme.inkMuted), lineWidth: 1)

                    func point(k: Double) -> CGPoint {
                        let yVal = min(0.0, max(-15.0, currentLogC - 0.5 * k * log10(2.0)))
                        let nx = CGFloat(k / 100.0)
                        let ny = CGFloat((yVal - (-15.0)) / 15.0)
                        return CGPoint(x: pad + nx * w, y: pad + h * (1 - ny))
                    }

                    var curve = Path()
                    for step in 0...100 {
                        let p = point(k: Double(step))
                        if step == 0 { curve.move(to: p) } else { curve.addLine(to: p) }
                    }
                    ctx.stroke(curve, with: .color(Theme.gold), lineWidth: 2.2)

                    let cursor = point(k: currentBits)
                    ctx.fill(Path(ellipseIn: CGRect(x: cursor.x - 5, y: cursor.y - 5, width: 10, height: 10)), with: .color(Theme.cyan))
                }
                .frame(width: 240, height: 165)
                .background(Theme.panel, in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.hairline, lineWidth: 1))

                VStack(alignment: .leading, spacing: 8) {
                    WidgetSlider(label: "log₁₀(C) budget", value: $log10C, range: 1...6, color: Theme.gold, format: "10^%.1f")
                    WidgetSlider(label: "Stored bits k", value: $bitsK, range: 1...100, color: Theme.cyan, format: "%.0f bits")

                    HStack(spacing: 8) {
                        ReadoutTile(title: "Nuclear cap C", value: String(format: "%.2e", cap), color: Theme.gold)
                        ReadoutTile(title: "Max overlap q", value: qBound >= 0.001 ? String(format: "%.4f", qBound) : String(format: "%.2e", qBound), color: qBound < 0.25 ? Theme.unstable : Theme.total)
                    }

                    MathProse(String(format: #"Cliff begins around $k = %.1f$ bits (above that, $q$ falls as $2^{-k/2}$)."#, crashBits), size: 11.5, color: Theme.inkMuted)
                }
            }
        }
    }
}

// MARK: - Shared Primitive UI Chrome & Canvas Helpers

private struct WidgetFrame<HeaderAccessory: View, BodyContent: View>: View {
    let badge: String
    let title: String
    let accent: Color
    let copyText: String
    @ViewBuilder let accessory: HeaderAccessory
    @ViewBuilder let content: BodyContent

    init(
        badge: String,
        title: String,
        accent: Color,
        copyText: String,
        @ViewBuilder accessory: () -> HeaderAccessory,
        @ViewBuilder body: () -> BodyContent
    ) {
        self.badge = badge
        self.title = title
        self.accent = accent
        self.copyText = copyText
        self.accessory = accessory()
        self.content = body()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 8) {
                Text(badge)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(accent)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2.5)
                    .background(accent.opacity(0.14), in: Capsule())
                MathProse(title, size: 13, color: Theme.ink, weight: .semibold)
                Spacer(minLength: 4)
                CopyButton(text: copyText, label: "@widget")
            }
            accessory
            content
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.well, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(accent.opacity(0.32), lineWidth: 1))
        .textSelection(.enabled)
    }
}

private struct CartesianPlotCanvas: View {
    let range: Double
    let draw: (GraphicsContext, CGPoint, CGFloat) -> Void

    var body: some View {
        Canvas { ctx, size in
            let origin = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
            let scale = min(size.width, size.height) / (2.0 * range)

            let step = range > 4 ? 2.0 : 1.0
            var grid = Path()
            var v = -floor(range)
            while v <= range {
                let x = origin.x + CGFloat(v) * scale
                let y = origin.y - CGFloat(v) * scale
                grid.move(to: CGPoint(x: x, y: 0))
                grid.addLine(to: CGPoint(x: x, y: size.height))
                grid.move(to: CGPoint(x: 0, y: y))
                grid.addLine(to: CGPoint(x: size.width, y: y))
                v += step
            }
            ctx.stroke(grid, with: .color(Theme.hairline), lineWidth: 1)

            var axes = Path()
            axes.move(to: CGPoint(x: 0, y: origin.y))
            axes.addLine(to: CGPoint(x: size.width, y: origin.y))
            axes.move(to: CGPoint(x: origin.x, y: 0))
            axes.addLine(to: CGPoint(x: origin.x, y: size.height))
            ctx.stroke(axes, with: .color(Theme.inkMuted.opacity(0.5)), lineWidth: 1)

            draw(ctx, origin, scale)
        }
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.hairline, lineWidth: 1))
    }
}

private func drawArrow(ctx: GraphicsContext, from start: CGPoint, to end: CGPoint, color: Color, width: CGFloat, dashed: Bool = false) {
    let dx = end.x - start.x
    let dy = end.y - start.y
    let len = hypot(dx, dy)
    guard len > 1.5 else { return }

    var shaft = Path()
    shaft.move(to: start)
    shaft.addLine(to: end)
    let style = dashed ? StrokeStyle(lineWidth: width, lineCap: .round, dash: [4, 3]) : StrokeStyle(lineWidth: width, lineCap: .round)
    ctx.stroke(shaft, with: .color(color), style: style)

    let ux = dx / len, uy = dy / len
    let headLen: CGFloat = min(8.0, len * 0.35)
    let px = -uy, py = ux
    var head = Path()
    head.move(to: end)
    head.addLine(to: CGPoint(x: end.x - headLen * ux + headLen * 0.45 * px, y: end.y - headLen * uy + headLen * 0.45 * py))
    head.addLine(to: CGPoint(x: end.x - headLen * ux - headLen * 0.45 * px, y: end.y - headLen * uy - headLen * 0.45 * py))
    head.closeSubpath()
    ctx.fill(head, with: .color(color))
}

private struct WidgetSlider: View {
    let label: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let color: Color
    var format: String = "%.2f"

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(Theme.inkSecondary)
                Spacer()
                Text(String(format: format, value))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(color)
            }
            Slider(value: $value, in: range)
                .tint(color)
                .controlSize(.mini)
        }
    }
}

private struct ReadoutTile: View {
    let title: String
    let value: String
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundStyle(Theme.inkMuted)
            Text(value)
                .font(.system(size: 12, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(color)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(color.opacity(0.32), lineWidth: 1))
    }
}

private struct Matrix2x2Box: View {
    let a: Double
    let b: Double
    let c: Double
    let d: Double
    let color: Color

    var body: some View {
        HStack(spacing: 4) {
            RoundedRectangle(cornerRadius: 1).fill(color.opacity(0.7)).frame(width: 2, height: 34)
            VStack(spacing: 3) {
                HStack(spacing: 10) {
                    Text(String(format: "%+.2f", a)).frame(width: 46, alignment: .trailing)
                    Text(String(format: "%+.2f", b)).frame(width: 46, alignment: .trailing)
                }
                HStack(spacing: 10) {
                    Text(String(format: "%+.2f", c)).frame(width: 46, alignment: .trailing)
                    Text(String(format: "%+.2f", d)).frame(width: 46, alignment: .trailing)
                }
            }
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(Theme.ink)
            RoundedRectangle(cornerRadius: 1).fill(color.opacity(0.7)).frame(width: 2, height: 34)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 5)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 6))
    }
}
