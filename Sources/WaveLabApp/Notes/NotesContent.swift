import Foundation

/// Curated symbol dictionary powering Massey-style hover/click callout panels and searchable glossary.
enum SymbolCatalog {
    static let entries: [SymbolEntry] = [
        // Vectors & Spaces
        SymbolEntry(
            id: "v_vec",
            latex: "v",
            title: "Column vector (state vector)",
            role: .vector,
            summary: #"An $n \times 1$ ordered column of numbers representing a state or data point in vector space."#,
            fields: [
                FieldAlias("Linear Algebra", #"Column vector ($n \times 1$)"#),
                FieldAlias("ML / Statistics", "Feature / embedding vector"),
                FieldAlias("Physics", #"State vector ("ket")"#)
            ],
            units: "dimensionless (unless carrying physical units)",
            gotcha: #"Unless specified otherwise, bare lowercase $v$ is ALWAYS a vertical $n \times 1$ column vector, never a row."#
        ),
        SymbolEntry(
            id: "u_vec",
            latex: "u",
            title: "Column vector",
            role: .vector,
            summary: #"An $m \times 1$ column vector paired with another vector in inner products $u^* v$ or outer products $u v^*$."#,
            fields: [
                FieldAlias("Linear Algebra", #"Column vector ($m \times 1$)"#),
                FieldAlias("ML / Statistics", "Activation / query vector")
            ]
        ),
        SymbolEntry(
            id: "v_star",
            latex: "v^*",
            title: "Adjoint row vector (conjugate transpose)",
            role: .vector,
            summary: #"Take the column vector $v$, transpose it into a $1 \times n$ horizontal row, and flip the sign of every imaginary part ($a + bi \mapsto a - bi$)."#,
            fields: [
                FieldAlias("Linear Algebra", "Conjugate transpose / dual covector"),
                FieldAlias("Real Geometry", #"Row transpose $v^{\mathsf{T}}$"#),
                FieldAlias("Physics", #"Conjugate row ("bra")"#)
            ],
            gotcha: #"Conjugating the entries is mandatory over complex numbers so squared length $v^* v = \sum_k |v_k|^2$ is always real and $\ge 0$ instead of $i^2 = -1$."#
        ),
        SymbolEntry(
            id: "C_field",
            latex: #"\mathbb{C}"#,
            title: "Complex number field",
            role: .dimension,
            summary: #"Scalars of the form $a + bi$ with real $a, b$ and $i^2 = -1$; carries both magnitude and phase/rotation angle."#,
            fields: [
                FieldAlias("Pure Math", #"Complex field $\mathbb{C}$"#),
                FieldAlias("Signal Processing", "Phasor / I-Q amplitude plane")
            ]
        ),
        SymbolEntry(
            id: "R_field",
            latex: #"\mathbb{R}"#,
            title: "Real number field",
            role: .dimension,
            summary: #"Standard real scalar line without complex phase."#,
            fields: [
                FieldAlias("Pure Math", #"Real field $\mathbb{R}$"#),
                FieldAlias("ML / Statistics", "Real scalar / float space")
            ]
        ),
        SymbolEntry(
            id: "m_rows",
            latex: "m",
            title: "Row count (vertical height)",
            role: .dimension,
            summary: #"Number of horizontal rows (vertical height) in an $m \times n$ matrix. In box-grid notation, $m$ sits vertically centered on the right crossbar of $\boxplus$."#,
            fields: [
                FieldAlias("Linear Algebra", "First index: rows (height)"),
                FieldAlias("NumPy / PyTorch", "shape[0]"),
                FieldAlias("Image / Screen", #"Height — opposite of $(x, y)$ coordinates!"#)
            ],
            gotcha: #"An $a \times b$ matrix ALWAYS has $a$ rows (height) and $b$ columns (width). Box-grid notation puts width on top and height on the right so you never have to memorize row-first order."#
        ),
        SymbolEntry(
            id: "n_cols",
            latex: "n",
            title: "Column count (horizontal width)",
            role: .dimension,
            summary: #"Number of vertical columns (horizontal width) in an $m \times n$ matrix, or entries in a column vector. In box-grid notation, $n$ sits centered directly above $\boxplus$."#,
            fields: [
                FieldAlias("Linear Algebra", "Second index: columns (width)"),
                FieldAlias("NumPy / PyTorch", "shape[1]")
            ],
            gotcha: #"In matrix multiplication $A B$, the column width of $A$ must equal the row height of $B$."#
        ),
        SymbolEntry(
            id: "box_shape",
            latex: #"\boxplus"#,
            title: "Box-grid matrix shape glyph",
            role: .dimension,
            summary: #"Geometric matrix-shape badge: width (columns) sits centered directly above $\boxplus$, height (rows) sits centered on its right crossbar, aligned vertically over the scalar field."#,
            fields: [
                FieldAlias("Alpha Labs Notation", "Width-top / height-side shape grid")
            ],
            gotcha: #"Fixes the screen (width, height) vs. linear-algebra (rows, cols) confusion at a glance."#
        ),

        // Operations & Norms
        SymbolEntry(
            id: "inner_prod",
            latex: "u^* v",
            title: #"Inner product (row $\times$ column $\to$ scalar)"#,
            role: .operation,
            summary: #"Multiply a $1 \times n$ conjugate-row $u^*$ by an $n \times 1$ column $v$ to collapse into a single scalar overlap in $\mathbb{C}$ (or $\mathbb{R}$): $\sum_{k=1}^n \overline{u_k} v_k$."#,
            fields: [
                FieldAlias("Linear Algebra", #"Hermitian inner product $u^* v$"#),
                FieldAlias("Euclidean Geometry", #"Dot product $u^{\mathsf{T}} v$"#),
                FieldAlias("ML / Statistics", "Unnormalized similarity / logit")
            ],
            gotcha: #"Inner product takes $(1 \times n)(n \times 1) \to 1 \times 1$ scalar. Flipping the order to $(m \times 1)(1 \times n)$ gives an $m \times n$ matrix (outer product)."#
        ),
        SymbolEntry(
            id: "outer_prod",
            latex: "u v^*",
            title: #"Outer product (column $\times$ row $\to$ rank-1 matrix)"#,
            role: .operation,
            summary: #"Multiply an $m \times 1$ column $u$ by a $1 \times n$ conjugate-row $v^*$ to build an $m \times n$ matrix whose $(i, j)$ entry is $u_i \overline{v_j}$."#,
            fields: [
                FieldAlias("Linear Algebra", #"Rank-1 dyadic / outer product $u v^*$"#),
                FieldAlias("ML / Attention", "Rank-1 weight update / Hebbian outer product"),
                FieldAlias("Physics", "Unnormalized ket-bra projector")
            ],
            gotcha: #"Always rank $1$ (NOT sum of ranks!), because every column is just a scalar multiple of the single column $u$."#
        ),
        SymbolEntry(
            id: "corr_stat",
            latex: #"\mathrm{corr}(x,y)"#,
            title: "Pearson correlation",
            role: .measure,
            summary: #"Centered, unit-normalized real inner product: $\frac{(x - \bar{x})^{\mathsf{T}} (y - \bar{y})}{\|x - \bar{x}\|_2 \|y - \bar{y}\|_2} \in [-1, 1]$."#,
            fields: [
                FieldAlias("Statistics / ML", "Cosine similarity of centered vectors"),
                FieldAlias("Linear Algebra", "Normalized inner product of mean-subtracted vectors")
            ]
        ),
        SymbolEntry(
            id: "A_op",
            latex: "A",
            title: "Linear operator / matrix",
            role: .matrix,
            summary: #"A linear map sending input column vectors to output column vectors. Finite-dimensional case: $m \times n$ matrix. Hermitian when $A^* = A$."#,
            fields: [
                FieldAlias("Linear Algebra", "Linear transformation / matrix"),
                FieldAlias("Functional Analysis", "Bounded linear operator"),
                FieldAlias("Physics", "Observable (when Hermitian)")
            ]
        ),
        SymbolEntry(
            id: "A_star",
            latex: "A^*",
            title: "Adjoint operator",
            role: .matrix,
            summary: #"Unique operator satisfying $(A^* u)^* v = u^* (A v)$ for all vectors $u, v$. For finite matrices this is conjugate transpose $\overline{A}^{\mathsf{T}}$, and it still works in infinite dimensions with no row/column grid!"#,
            fields: [
                FieldAlias("Linear Algebra", #"Conjugate transpose $\overline{A}^{\mathsf{T}}$"#),
                FieldAlias("Functional Analysis", "Hilbert-space adjoint"),
                FieldAlias("Physics", #"Hermitian conjugate $A^{\dagger}$"#)
            ],
            gotcha: #"Hermitian ($A^* = A$) guarantees real eigenvalues, NOT positive eigenvalues. Negative real eigenvalues are completely allowed for Hermitian matrices!"#
        ),
        SymbolEntry(
            id: "G_gram",
            latex: "G",
            title: "Gram / inner-product matrix",
            role: .matrix,
            summary: #"Square matrix with entries $G_{ij} = v_i^* v_j$ recording pairwise overlaps between candidate states. Must be positive semidefinite ($G \succeq 0$) so probabilities stay $\ge 0$."#,
            fields: [
                FieldAlias("Linear Algebra", "Gram matrix / positive semidefinite kernel"),
                FieldAlias("ML / Statistics", "Kernel / empirical covariance matrix"),
                FieldAlias("Physics", #"State inner-product metric (distinct from Newton $G_N$)"#)
            ],
            gotcha: #"Valid covariance matrices CAN have negative off-diagonal correlations and still have all eigenvalues $> 0$. Failure only happens when an eigenvalue itself drops below $0$."#
        ),
        SymbolEntry(
            id: "psd_rel",
            latex: #"\succeq 0"#,
            title: "Positive semidefinite (PSD)",
            role: .operation,
            summary: #"$G \succeq 0$ (Loewner order) means $G$ is Hermitian ($G^* = G$) AND every eigenvalue $\lambda_k \ge 0$, equivalently $v^* G v \ge 0$ for every vector $v$."#,
            fields: [
                FieldAlias("Linear Algebra / Convex Opt", #"Positive semidefinite cone ($G \succeq 0$)"#),
                FieldAlias("ML / Statistics", "Valid covariance / Mercer kernel matrix"),
                FieldAlias("Physics", "Ghost-free / unitary inner product")
            ]
        ),
        SymbolEntry(
            id: "lambda_eig",
            latex: #"\lambda_k"#,
            title: "Eigenvalue (\"ghost\" if negative in $G$)",
            role: .dimension,
            summary: #"Scalar multiplier $\lambda$ where $A v = \lambda v$. If the Gram matrix $G$ has any eigenvalue $\lambda < 0$, physicists call that negative-norm direction a \"ghost.\""#,
            fields: [
                FieldAlias("Linear Algebra", "Eigenvalue / spectral point"),
                FieldAlias("Physics", #"Negative eigenvalue of $G$ ("ghost")"#)
            ],
            gotcha: #"Nothing spooky happens: \"ghost\" is literally 1960s slang for $G$ having an eigenvalue $\lambda < 0$ (meaning $G$ fails positive semidefiniteness)."#
        ),
        SymbolEntry(
            id: "sigma_sv",
            latex: #"\sigma_k"#,
            title: "Singular values (ellipsoid semi-axes)",
            role: .dimension,
            summary: #"Non-negative semi-axes $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ of the output ellipsoid $\{B v : \|v\|_2 = 1\}$; equal to square roots of eigenvalues of $B^* B$."#,
            fields: [
                FieldAlias("Linear Algebra", "Singular values (from SVD)"),
                FieldAlias("Geometry", "Half-lengths (semi-axes) of mapped unit sphere")
            ],
            gotcha: #"An $m \times n$ matrix has $\min(m, n)$ singular values — not just one!"#
        ),
        SymbolEntry(
            id: "op_norm",
            latex: #"\|B\|_{\mathrm{op}}"#,
            title: "Operator norm (largest singular value)",
            role: .operation,
            summary: #"Maximum stretch factor on unit vectors: $\sup_{\|v\|_2 = 1} \|B v\|_2 = \sigma_1$ (the single longest semi-axis; for Hermitian $B$, $\max_k |\lambda_k|$)."#,
            fields: [
                FieldAlias("Functional Analysis", #"Operator norm / induced $\ell^2$ norm"#),
                FieldAlias("ML", "Spectral norm")
            ]
        ),
        SymbolEntry(
            id: "hs_norm",
            latex: #"\|B\|_2"#,
            title: "Hilbert-Schmidt / Frobenius norm",
            role: .operation,
            summary: #"Root-sum-of-squares of all singular values: $\sqrt{\sum_k \sigma_k^2} = \sqrt{\sum_{i,j} |B_{ij}|^2}$."#,
            fields: [
                FieldAlias("Linear Algebra / ML", "Frobenius norm"),
                FieldAlias("Operator Theory", #"Hilbert-Schmidt $L^2$ norm"#)
            ]
        ),
        SymbolEntry(
            id: "nuc_norm",
            latex: #"\|B\|_1"#,
            title: "Nuclear / trace norm",
            role: .operation,
            summary: #"The $\ell^1$ sum of ALL singular values: $\sum_k \sigma_k$. Finite nuclear norm guarantees the semi-axes shrink fast enough to cap packable orthogonal states."#,
            fields: [
                FieldAlias("Convex Optimization / ML", "Nuclear norm (convex surrogate for rank)"),
                FieldAlias("Operator Theory", #"Trace-class $L^1$ norm"#)
            ]
        ),
        SymbolEntry(
            id: "kron_prod",
            latex: #"\otimes"#,
            title: "Kronecker / tensor product",
            role: .operation,
            summary: #"Combines an $m$-dim subsystem and an $n$-dim subsystem into an $(m \cdot n)$-dim joint system by multiplying each entry of $A$ by the entire matrix $B$."#,
            fields: [
                FieldAlias("Linear Algebra / Matrix Calculus", "Kronecker product"),
                FieldAlias("Probability", #"Independent joint distribution $p \otimes q$"#),
                FieldAlias("Quantum Information", "Composite subsystem tensor product")
            ],
            gotcha: #"NOT the 3D cross product! Dimension multiplies ($m \cdot n$), unlike direct sum ($m + n$)."#
        ),

        // Divergences & Constants
        SymbolEntry(
            id: "div_vec",
            latex: #"\nabla\cdot\mathbf{g}"#,
            title: "Vector-calculus divergence",
            role: .geometry,
            summary: #"Net outward vector flux per unit volume: $\frac{\partial g_x}{\partial x} + \frac{\partial g_y}{\partial y} + \frac{\partial g_z}{\partial z}$. Negative wherever field arrows point inward (like gravity pulling toward mass)."#,
            fields: [
                FieldAlias("Vector Calculus", "Divergence of vector field"),
                FieldAlias("Physics", "Flux density (Gauss's law)")
            ],
            gotcha: "Completely unrelated to information-theoretic KL divergence!"
        ),
        SymbolEntry(
            id: "d_kl",
            latex: #"D_{\mathrm{KL}}"#,
            title: "Kullback-Leibler divergence",
            role: .measure,
            summary: #"Asymmetric discrepancy between two probability distributions: $\sum_i P_i \log_2(P_i / Q_i)$. Not a symmetric metric and fails triangle inequality."#,
            fields: [
                FieldAlias("Information Theory / ML", "Relative entropy / KL divergence")
            ],
            units: #"bits (with $\log_2$) or nats (with $\ln$)"#
        ),
        SymbolEntry(
            id: "w_p",
            latex: #"W_p"#,
            title: "Wasserstein distance",
            role: .measure,
            summary: #"True symmetric metric distance (earth-mover cost) between two probability distributions on a metric space; satisfies symmetry and triangle inequality."#,
            fields: [
                FieldAlias("Optimal Transport / ML", #"Wasserstein-$p$ / Earth Mover's distance"#)
            ]
        ),
        SymbolEntry(
            id: "G_N",
            latex: "G_N",
            title: "Newton's gravitational constant",
            role: .constant,
            summary: #"Conversion factor coupling mass-energy density to gravitational acceleration and spacetime curvature ($\approx 6.6743 \times 10^{-11}$)."#,
            fields: [
                FieldAlias("Physics", "Universal gravitational constant")
            ],
            units: #"$\mathrm{m}^3 \cdot \mathrm{kg}^{-1} \cdot \mathrm{s}^{-2}$"#
        ),
        SymbolEntry(
            id: "c_light",
            latex: "c",
            title: "Speed of light",
            role: .constant,
            summary: #"Universal causal signal speed ($\approx 2.9979 \times 10^8\,\mathrm{m}/\mathrm{s}$) linking space and time units and energy to mass ($E = m c^2$)."#,
            fields: [
                FieldAlias("Relativity", #"Causal cone speed $c$"#)
            ],
            units: #"$\mathrm{m} \cdot \mathrm{s}^{-1}$"#
        ),
        SymbolEntry(
            id: "hbar",
            latex: #"\hbar"#,
            title: "Reduced Planck constant",
            role: .constant,
            summary: #"Quantum of action ($\approx 1.0546 \times 10^{-34}\,\mathrm{J}\cdot\mathrm{s}$), converting angular frequency ($\mathrm{s}^{-1}$) to energy ($\mathrm{J}$)."#,
            fields: [
                FieldAlias("Quantum Mechanics", #"Action quantum $h / (2\pi)$"#)
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^2 \cdot \mathrm{s}^{-1}\; (\mathrm{J}\cdot\mathrm{s})$"#,
            gotcha: #"Joule-seconds ($\mathrm{J}\cdot\mathrm{s}$, action), NOT joules per second ($\mathrm{J}/\mathrm{s}$, power)."#
        ),
        SymbolEntry(
            id: "l_P2",
            latex: #"\ell_P^2"#,
            title: "Planck area",
            role: .constant,
            summary: #"Fundamental quantum-gravity area scale $\frac{G_N \hbar}{c^3}$ ($\approx 2.612 \times 10^{-70}\,\mathrm{m}^2$) where collapse prevents finer spatial localization."#,
            fields: [
                FieldAlias("Quantum Gravity", #"Planck area $\ell_P^2$"#)
            ],
            units: #"$\mathrm{m}^2$"#
        ),
        SymbolEntry(
            id: "g_coup",
            latex: "g",
            title: "Dimensionless gravity coupling",
            role: .constant,
            summary: #"Ratio of Planck area to macroscopic box area: $g = \frac{\ell_P^2}{L^2} = \frac{G_N \hbar}{c^3 L^2}$. Perturbation theory expands as a Taylor series around $g = 0$."#,
            fields: [
                FieldAlias("Quantum Gravity", #"Dimensionless coupling ($G_N / L^2$ in $\hbar = c = 1$)"#)
            ],
            units: "dimensionless ($1$)",
            gotcha: #"Taylor series around $g = 0$ is completely blind to non-analytic $e^{-1/g}$ effects like black-hole state counts!"#
        ),
        SymbolEntry(
            id: "k_B",
            latex: "k_B",
            title: "Boltzmann constant",
            role: .constant,
            summary: #"Unit converter ($\approx 1.3806 \times 10^{-23}\,\mathrm{J}/\mathrm{K}$) mapping temperature in Kelvin to thermal energy in Joules."#,
            fields: [
                FieldAlias("Statistical Mechanics", "Entropy / temperature unit factor")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^2 \cdot \mathrm{s}^{-2} \cdot \mathrm{K}^{-1}\; (\mathrm{J}/\mathrm{K})$"#
        ),
        SymbolEntry(
            id: "T_temp",
            latex: "T",
            title: "Temperature",
            role: .constant,
            summary: "Macroscopic thermodynamic temperature scale.",
            fields: [
                FieldAlias("Thermodynamics", "Absolute temperature")
            ],
            units: #"$\mathrm{K}$ (Kelvin)"#
        ),
        SymbolEntry(
            id: "beta_therm",
            latex: #"\beta"#,
            title: "Inverse thermal energy",
            role: .constant,
            summary: #"$\beta = \frac{1}{k_B T}$ in units of inverse Joules ($\mathrm{J}^{-1}$), so $\beta H$ inside $\exp(-\beta H)$ is strictly dimensionless."#,
            fields: [
                FieldAlias("Statistical Mechanics", "Inverse temperature / Boltzmann exponent weight"),
                FieldAlias("Operator Theory", "KMS strip width / damping multiplier")
            ],
            units: #"$\mathrm{kg}^{-1} \cdot \mathrm{m}^{-2} \cdot \mathrm{s}^2\; (\mathrm{J}^{-1})$"#
        ),
        SymbolEntry(
            id: "A_area",
            latex: "A",
            title: "Boundary / horizon surface area",
            role: .geometry,
            summary: #"2D surface area $4\pi R^2$ of a ball boundary or horizon, capping maximum distinguishable quantum states via Bekenstein-Hawking."#,
            fields: [
                FieldAlias("Geometry", "Boundary surface area")
            ],
            units: #"$\mathrm{m}^2$"#
        ),

        // Stress-Energy T_munu & Entries
        SymbolEntry(
            id: "T_munu",
            latex: #"T_{\mu\nu}"#,
            title: #"The $4 \times 4$ Stress-Energy Matrix"#,
            role: .matrix,
            summary: #"Symmetric $4 \times 4$ matrix recording energy density, momentum density, energy flux, pressure, and shear stress. Every entry shares base unit $\mathrm{kg}\cdot\mathrm{m}^{-1}\cdot\mathrm{s}^{-2}$."#,
            fields: [
                FieldAlias("General Relativity", "Stress-energy-momentum tensor"),
                FieldAlias("Continuum Mechanics", "4D flux/stress density matrix")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}\; (\mathrm{Pa} = \mathrm{J}/\mathrm{m}^3)$"#
        ),
        SymbolEntry(
            id: "u_edens",
            latex: "u",
            title: #"Energy density ($T_{00}$)"#,
            role: .geometry,
            summary: #"Energy per unit volume ($\mathrm{J}/\mathrm{m}^3$) sitting at top-left $T_{00}$."#,
            fields: [
                FieldAlias("Continuum Physics", "Volumetric energy density")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}\; (\mathrm{J}/\mathrm{m}^3)$"#
        ),
        SymbolEntry(
            id: "cp_mom",
            latex: "c p_i",
            title: #"Speed of light $\times$ momentum density"#,
            role: .geometry,
            summary: #"Momentum per volume $p_i$ multiplied by $c$ so its units match energy density $\mathrm{kg}\cdot\mathrm{m}^{-1}\cdot\mathrm{s}^{-2}$. Occupies the top row $T_{0i}$."#,
            fields: [
                FieldAlias("Relativity", #"Normalized momentum density $c p_i$"#)
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}$"#
        ),
        SymbolEntry(
            id: "S_flux",
            latex: "S_i / c",
            title: #"Energy flux $\div c$"#,
            role: .geometry,
            summary: #"Energy flow per area per second ($\mathrm{kg}\cdot\mathrm{s}^{-3}$) divided by $c$ to match $\mathrm{kg}\cdot\mathrm{m}^{-1}\cdot\mathrm{s}^{-2}$. Because $E = m c^2$, $S_i / c = c p_i$ automatically, making $T_{0i} = T_{i0}$."#,
            fields: [
                FieldAlias("Relativity", "Symmetrized energy flux")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}$"#
        ),
        SymbolEntry(
            id: "P_press",
            latex: "P_i",
            title: "Normal pressure",
            role: .geometry,
            summary: #"Normal force pushing perpendicular to a face per unit area ($\mathrm{N}/\mathrm{m}^2 = \mathrm{Pa}$)."#,
            fields: [
                FieldAlias("Fluid / Solid Mechanics", "Normal stress / pressure")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}\; (\mathrm{Pa})$"#
        ),
        SymbolEntry(
            id: "sigma_shear",
            latex: #"\sigma_{ij}"#,
            title: "Shear stress",
            role: .geometry,
            summary: #"Sideways dragging force tangent to face $j$ in direction $i$ per unit area. Torque balance forces $\sigma_{ij} = \sigma_{ji}$."#,
            fields: [
                FieldAlias("Continuum Mechanics", "Off-diagonal shear stress")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^{-1} \cdot \mathrm{s}^{-2}\; (\mathrm{Pa})$"#
        ),

        // Curvature & Moments
        SymbolEntry(
            id: "R_riemann",
            latex: #"\mathcal{R}"#,
            title: #"Riemann curvature operator ($6 \times 6$ in 4D)"#,
            role: .matrix,
            summary: #"Symmetric $6 \times 6$ matrix acting on the 6 coordinate 2-planes of 4D spacetime. After the 1 Bianchi trace identity ($21 - 1 = 20$), it has 20 independent numbers."#,
            fields: [
                FieldAlias("Differential Geometry", #"Riemann curvature 2-form operator on $\Lambda^2(\mathbb{R}^4)$"#)
            ]
        ),
        SymbolEntry(
            id: "Ricci",
            latex: #"R_{\mu\nu}"#,
            title: "Ricci matrix (10 numbers in 4D)",
            role: .matrix,
            summary: #"Volume-shrinking trace part of $\mathcal{R}$. Einstein's equation locks these 10 numbers directly to local matter $T_{\mu\nu}$; in empty space ($T_{\mu\nu} = 0$), all 10 Ricci numbers vanish."#,
            fields: [
                FieldAlias("Geometry / GR", "Ricci contraction (volume change)")
            ]
        ),
        SymbolEntry(
            id: "Weyl",
            latex: #"W_{\mu\nu\rho\sigma}"#,
            title: "Weyl curvature (10 numbers in 4D, 0 in 3D)",
            role: .matrix,
            summary: #"Trace-free orthogonal complement of Ricci in $\mathcal{R}$. Carries volume-preserving tidal stretch-and-squish and gravitational waves through empty vacuum ($T_{\mu\nu} = 0$)."#,
            fields: [
                FieldAlias("Geometry / GR", "Conformal / trace-free Weyl curvature")
            ],
            gotcha: #"Identically $0$ in 3D because 6 total Riemann components minus 6 Ricci components leaves zero!"#
        ),
        SymbolEntry(
            id: "choose_D2",
            latex: #"\binom{D}{2}"#,
            title: #"Combinations: $D$ choose 2"#,
            role: .dimension,
            summary: #"$\frac{D(D-1)}{2}$: counts distinct unordered 2D coordinate planes in $D$ dimensions ($1$ in 2D, $3$ in 3D, $6$ in 4D)."#,
            fields: [
                FieldAlias("Combinatorics", #"Binomial coefficient $\binom{D}{2}$"#)
            ]
        ),
        SymbolEntry(
            id: "Phi_grav",
            latex: #"\Phi(r)"#,
            title: "Gravitational scalar potential",
            role: .geometry,
            summary: #"Integrated $\frac{1}{\|r - x\|}$ mass-density response outside $\mathrm{Ball}(R)$, whose $r^{-(\ell+1)}$ expansion defines the unnormalized trace-free spatial moments $M, \mathbf{P}, Q_{ij}$."#,
            fields: [
                FieldAlias("Potential Theory", "Newtonian / Green's kernel integral")
            ],
            units: #"$\mathrm{m}^2 \cdot \mathrm{s}^{-2}\; (\mathrm{J}/\mathrm{kg})$"#
        ),
        SymbolEntry(
            id: "M_mass",
            latex: "M",
            title: "0th spatial moment (total mass)",
            role: .geometry,
            summary: #"Integral $\int \rho(x)\,d^3x$ over $\mathrm{Ball}(R)$; controls the strongest $1/r$ far-field gravitational tail."#,
            fields: [
                FieldAlias("Measure / Moments", "0th spatial moment"),
                FieldAlias("Physics", #"Monopole / total mass-energy $E / c^2$"#)
            ],
            units: #"$\mathrm{kg}$"#
        ),
        SymbolEntry(
            id: "P_dipole",
            latex: #"\mathbf{P}"#,
            title: "1st spatial moment (unnormalized center of mass)",
            role: .geometry,
            summary: #"Integral $\int x \rho(x)\,d^3x$ (divide by $M$ to get center-of-mass vector); controls the $1/r^2$ tail."#,
            fields: [
                FieldAlias("Measure / Moments", "1st unnormalized vector moment"),
                FieldAlias("Physics", "Mass dipole")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}$"#
        ),
        SymbolEntry(
            id: "Q_quad",
            latex: "Q_{ij}",
            title: "Trace-free 2nd spatial moment tensor",
            role: .geometry,
            summary: #"Integral $\int (3x_i x_j - \|x\|^2 \delta_{ij})\rho\,d^3x$. Analogous to a covariance matrix with its trace subtracted so spherical shells have $Q_{ij} = 0$."#,
            fields: [
                FieldAlias("Measure / Moments", "Traceless 2nd harmonic tensor moment"),
                FieldAlias("Physics", #"Quadrupole tensor ($2^2 = 4$ lobes)"#)
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^2$"#
        ),

        // Foundations, Measures & Packing
        SymbolEntry(
            id: "tau_trace",
            latex: #"\tau"#,
            title: #"Normalized Type $\mathrm{II}_1$ trace"#,
            role: .measure,
            summary: #"Normalized linear functional with $\tau(I) = 1$ constructed cleanly as a constant-value direct limit on $2^n \times 2^n$ embeddings (NOT dividing $\infty / \infty$!)."#,
            fields: [
                FieldAlias("Operator Algebras", "Murray-von Neumann finite normalized trace")
            ],
            gotcha: #"Exists on Type $\mathrm{II}_1$ factors, whereas Type $\mathrm{I}_\infty = B(\mathcal{H})$ provably has NO finite normalized trace."#
        ),
        SymbolEntry(
            id: "H_ham",
            latex: "H",
            title: "Energy operator (Hamiltonian)",
            role: .matrix,
            summary: #"Hermitian generator of continuous time evolution $\exp(-i H t / \hbar)$ and thermal/energy damping $\exp(-\beta H)$."#,
            fields: [
                FieldAlias("Operator Theory", "Self-adjoint semigroup generator"),
                FieldAlias("Probability / PDE", "Fokker-Planck / heat generator")
            ],
            units: #"$\mathrm{kg} \cdot \mathrm{m}^2 \cdot \mathrm{s}^{-2}\; (\mathrm{J})$"#
        ),
        SymbolEntry(
            id: "Omega_prob",
            latex: #"(\Omega,\Sigma,\mu)"#,
            title: "Classical measure / probability space",
            role: .measure,
            summary: #"Set $\Omega$, Boolean $\sigma$-algebra $\Sigma$, and countably additive measure $\mu$. By Gelfand-Naimark, $L^\infty(\Omega, \Sigma, \mu)$ IS every commutative operator algebra."#,
            fields: [
                FieldAlias("Measure Theory", "Measure space"),
                FieldAlias("Quantum Comparison", #"Noncommutative lift replaces $\Sigma$ with orthogonal projections $P^2 = P = P^*$"#)
            ]
        ),
        SymbolEntry(
            id: "q_fid",
            latex: "q",
            title: "Preparation overlap / fidelity",
            role: .measure,
            summary: #"Guaranteed lower bound $|e_j^* (T u_j)| \ge q \in [0, 1]$ measuring how accurately energy-filtered vectors reach target states."#,
            fields: [
                FieldAlias("Hilbert Geometry", "Minimum target overlap / fidelity")
            ],
            units: "dimensionless ($1$)"
        ),
        SymbolEntry(
            id: "N_states",
            latex: "N",
            title: #"Mutually orthogonal state count ($2^k$)"#,
            role: .dimension,
            summary: #"Number of $100\%$ distinguishable orthogonal basis vectors $e_1,\dots,e_N$ inside the code. $k$ bits or qubits spans $\mathbb{C}^{2^k}$, giving $N = 2^k$ orthogonal basis vectors."#,
            fields: [
                FieldAlias("Information Theory", #"$2^k$ distinguishable codewords"#)
            ],
            gotcha: #"1 qubit has $N = 2$ orthogonal basis vectors because dimension is $2^1 = 2$ (NOT because of real and imaginary parts)."#
        ),
        SymbolEntry(
            id: "C_nuc",
            latex: "C",
            title: "Nuclear-norm semi-axis budget",
            role: .constant,
            summary: #"Sum of all singular values $\sum_k \sigma_k$ of the energy-filter map $T$. Caps achievable preparation fidelity at $q \le \frac{C}{\sqrt{N}}$."#,
            fields: [
                FieldAlias("Functional Analysis", "Trace-class / nuclear capacity")
            ]
        ),
        SymbolEntry(
            id: "k_bits",
            latex: #"k_{\max}"#,
            title: "Bekenstein-Hawking bit ceiling",
            role: .measure,
            summary: #"Maximum bits storable in a region before gravitational collapse swells the horizon past radius $R$: $\frac{A}{4 \ell_P^2 \ln 2}$ bits (scales with area $A$, not volume)."#,
            fields: [
                FieldAlias("Quantum Gravity / Information", "Area-law capacity bound")
            ],
            units: "bits"
        )
    ]

    static let byID: [String: SymbolEntry] = Dictionary(uniqueKeysWithValues: entries.map { ($0.id, $0) })

    static func entry(for id: String) -> SymbolEntry? { byID[id] }
}

// MARK: - Copy Helpers

extension SymbolEntry {
    func copyableText(includePhysics: Bool) -> String {
        var lines: [String] = []
        lines.append("$\(latex)$ — \(title) [\(role.rawValue)]")
        lines.append(summary)
        if let units {
            lines.append("Base SI Units: \(units)")
        }
        let aliases = fields.filter { includePhysics || !$0.field.localizedCaseInsensitiveContains("physics") }
        if !aliases.isEmpty {
            lines.append("Across Fields:")
            for alias in aliases {
                lines.append("- \(alias.field): \(alias.name)")
            }
        }
        if let gotcha {
            lines.append("Gotcha: \(gotcha)")
        }
        return lines.joined(separator: "\n")
    }
}

extension InteractiveEquation {
    func copyableLatex(useBoxNotation: Bool) -> String {
        pieces.map { piece in
            switch piece {
            case .sym(_, let id, let override):
                return override ?? SymbolCatalog.entry(for: id)?.latex ?? id
            case .plain(_, let latex):
                return latex
            case .text(_, let string):
                return string.trimmingCharacters(in: .whitespaces).isEmpty ? " " : " \\text{\(string)} "
            case .matrixSpace(_, _, let fieldLatex, _, let rowsLatex, _, let colsLatex):
                if useBoxNotation {
                    return #"\overset{\overset{\#(colsLatex)}{\boxplus}\mathrlap{\,\vcenter{\scriptscriptstyle \#(rowsLatex)}}}{\#(fieldLatex)}"#
                } else {
                    return #"\#(fieldLatex)^{\#(rowsLatex) \times \#(colsLatex)}"#
                }
            case .unitTag(_, let latex):
                return #" \; [\mathrm{SI}:\; \#(latex)]"#
            }
        }
        .joined(separator: " ")
        .replacingOccurrences(of: "  ", with: " ")
        .trimmingCharacters(in: .whitespaces)
    }
}

extension NoteCard {
    func copyableMarkdown(useBoxNotation: Bool) -> String {
        var lines: [String] = ["## \(title)"]
        if let subtitle { lines.append("_\(subtitle)_") }
        for block in blocks {
            switch block {
            case .prose(_, let text):
                lines.append(text)
            case .bullets(_, let items):
                for item in items { lines.append("- \(item)") }
            case .equation(let eq):
                if let label = eq.label { lines.append("**\(label):**") }
                lines.append("$$\n\(eq.copyableLatex(useBoxNotation: useBoxNotation))\n$$")
                if let caption = eq.caption { lines.append(caption) }
            case .callout(_, let title, _, let text):
                lines.append("> **\(title):** \(text)")
            case .siTable(_, let rows):
                lines.append("| Symbol | Quantity | Value | Base SI Units |")
                lines.append("|---|---|---|---|")
                for row in rows {
                    lines.append("| $\(row.latex)$ | \(row.quantity) | \(row.value) | $\(row.baseUnitsLatex)$ |")
                }
            case .stressEnergyMatrix:
                lines.append("$$\nT_{\\mu\\nu} = \\begin{pmatrix} u & c p_x & c p_y & c p_z \\\\ S_x/c & P_x & \\sigma_{xy} & \\sigma_{xz} \\\\ S_y/c & \\sigma_{yx} & P_y & \\sigma_{yz} \\\\ S_z/c & \\sigma_{zx} & \\sigma_{zy} & P_z \\end{pmatrix}\n$$")
            case .widget(_, let spec):
                lines.append("`\(spec.directiveString)`")
            }
        }
        return lines.joined(separator: "\n\n")
    }
}

extension MathWidgetSpec {
    var directiveString: String {
        switch self {
        case .svdEllipsoid(let a11, let a12, let a21, let a22, let showBTB):
            return String(format: "@widget svd-ellipsoid(a11=%.2f, a12=%.2f, a21=%.2f, a22=%.2f, showBTB=%@)", a11, a12, a21, a22, showBTB ? "true" : "false")
        case .psdGram(let g11, let g12, let g22):
            return String(format: "@widget psd-gram(g11=%.2f, g12=%.2f, g22=%.2f)", g11, g12, g22)
        case .outerProduct(let u1, let u2, let v1, let v2):
            return String(format: "@widget outer-product(u1=%.2f, u2=%.2f, v1=%.2f, v2=%.2f)", u1, u2, v1, v2)
        case .divergenceField(let mass):
            return String(format: "@widget divergence-field(mass=%.2f)", mass)
        case .packingBound(let cap, let bits):
            return String(format: "@widget packing-bound(C=%.1f, k=%.0f)", cap, bits)
        }
    }
}

// MARK: - Curated Chapters

enum NotesLibrary {
    static let chapters: [NoteChapter] = [
        // CHAPTER 1
        NoteChapter(
            id: "lin-alg-vectors",
            title: "Vectors & Products",
            icon: "arrow.up.right.and.arrow.down.left.rectangle",
            summary: #"Column/row vectors, adjoints, inner vs. dot products, correlation, and rank-1 outer products with zero bra-ket notation."#,
            cards: [
                NoteCard(
                    id: "vectors-adjoint",
                    title: "Column Vectors & Conjugate Transpose Adjoint",
                    subtitle: "Replacing bra-ket notation with explicit vector orientation",
                    blocks: [
                        .prose(
                            id: "p1",
                            text: #"Every bare lowercase vector $v$ is an $n \times 1$ vertical column vector. Its adjoint $v^* = \overline{v}^{\mathsf{T}}$ transposes it into a $1 \times n$ horizontal row vector and conjugates every complex component ($a + bi \mapsto a - bi$)."#
                        ),
                        .equation(InteractiveEquation(
                            id: "eq-vec-def",
                            label: "COLUMN VECTOR & ROW ADJOINT",
                            pieces: [
                                .s("v_vec"), .p(#"\in"#), .mat(field: "C_field", fieldLatex: #"\mathbb{C}"#, rows: "n_cols", rowsLatex: "n", cols: "n_cols", colsLatex: "1"),
                                .t("   and   "),
                                .s("v_star"), .p("="), .p(#"\overline{v}^{\mathsf{T}} \in"#),
                                .mat(field: "C_field", fieldLatex: #"\mathbb{C}"#, rows: "m_rows", rowsLatex: "1", cols: "n_cols", colsLatex: "n")
                            ],
                            caption: #"Conjugating entries guarantees the squared length $v^* v = \sum_k |v_k|^2$ is always real and $\ge 0$ instead of $i^2 = -1$."#
                        ))
                    ]
                ),
                NoteCard(
                    id: "inner-outer-products",
                    title: "Inner Product, Dot Product, Correlation & Outer Product",
                    subtitle: #"Row $\times$ column collapses to a scalar; column $\times$ row expands to a rank-1 matrix"#,
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-dot",
                            label: #"REAL DOT PRODUCT (EUCLIDEAN $\mathbb{R}^n$)"#,
                            pieces: [
                                .s("u_vec", #"u^{\mathsf{T}}"#), .s("v_vec"), .p("="), .p(#"\sum_{k=1}^{n} u_k v_k \in"#), .s("R_field")
                            ]
                        )),
                        .equation(InteractiveEquation(
                            id: "eq-inner",
                            label: #"COMPLEX INNER PRODUCT ($1 \times 1$ SCALAR)"#,
                            pieces: [
                                .s("inner_prod"), .p("="), .p(#"\sum_{k=1}^{n} \overline{u_k}\,v_k \in"#), .s("C_field")
                            ],
                            caption: #"Same shape logic: a $(1 \times n)$ row times an $(n \times 1)$ column produces a single scalar overlap."#
                        )),
                        .equation(InteractiveEquation(
                            id: "eq-corr",
                            label: "STATISTICAL CORRELATION",
                            pieces: [
                                .s("corr_stat"), .p("="), .p(#"\frac{(x-\bar{x})^{\mathsf{T}}(y-\bar{y})}{\|x-\bar{x}\|_2\,\|y-\bar{y}\|_2} \in [-1, 1]"#)
                            ],
                            caption: "Literally a mean-centered, unit-normalized real inner product."
                        )),
                        .equation(InteractiveEquation(
                            id: "eq-outer",
                            label: "OUTER PRODUCT (ALWAYS RANK 1)",
                            pieces: [
                                .s("outer_prod"), .p(#"= \begin{pmatrix} 2 \\ 3 \end{pmatrix} \begin{pmatrix} 5 & 7 \end{pmatrix} = \begin{pmatrix} 10 & 14 \\ 15 & 21 \end{pmatrix}"#),
                                .p(#"\in"#), .mat(rows: "m_rows", rowsLatex: "2", cols: "n_cols", colsLatex: "2")
                            ],
                            caption: #"Why rank $1$ (never sum of ranks): every column is a scalar multiple of the single column $u$ (here $5u$ and $7u$)."#
                        )),
                        .widget(id: "w-outer", spec: .outerProduct())
                    ]
                )
            ]
        ),

        // CHAPTER 2
        NoteChapter(
            id: "matrices-norms-ghosts",
            title: "Matrices, Norms & Ghosts",
            icon: "square.grid.2x2",
            summary: #"Hermitian vs. PSD, Gram eigenvalues ("ghosts"), SVD semi-axis norms, box-grid shape notation, and Kronecker products."#,
            cards: [
                NoteCard(
                    id: "matrix-shapes-box",
                    title: "Matrix Shapes & York's Box-Grid Notation",
                    subtitle: "Width (columns) on top, height (rows) centered on the right crossbar",
                    blocks: [
                        .prose(
                            id: "box-prose",
                            text: #"In standard linear algebra and PyTorch/NumPy, an $m \times n$ matrix has $m$ rows (height) and $n$ columns (width) — opposite to screen coordinates $(x, y)$. Toggle "Box Matrix Shape" above to flip between standard notation and box-grid notation:"#
                        ),
                        .equation(InteractiveEquation(
                            id: "eq-box-demo",
                            label: "UNAMBIGUOUS MATRIX SPACE",
                            pieces: [
                                .p("B"), .p(#"\in"#), .mat(field: "C_field", fieldLatex: #"\mathbb{C}"#, rows: "m_rows", rowsLatex: "m", cols: "n_cols", colsLatex: "n"),
                                .t("   example (2 rows, 3 cols):   "),
                                .p("M"), .p(#"\in"#), .mat(field: "C_field", fieldLatex: #"\mathbb{C}"#, rows: "m_rows", rowsLatex: "2", cols: "n_cols", colsLatex: "3")
                            ],
                            caption: #"Try hovering or clicking $n$, $m$, $\boxplus$, or $\mathbb{C}$ individually in the equation above."#
                        )),
                        .equation(InteractiveEquation(
                            id: "eq-box-mult",
                            label: "MATRIX MULTIPLICATION DIMENSIONS",
                            pieces: [
                                .s("A_op"), .p(#"\in"#), .mat(rows: "m_rows", rowsLatex: "k", cols: "n_cols", colsLatex: "m"),
                                .t(",  "),
                                .p("B"), .p(#"\in"#), .mat(rows: "m_rows", rowsLatex: "m", cols: "n_cols", colsLatex: "n"),
                                .p(#"\implies AB \in"#), .mat(rows: "m_rows", rowsLatex: "k", cols: "n_cols", colsLatex: "n")
                            ]
                        ))
                    ]
                ),
                NoteCard(
                    id: "hermitian-psd-ghost",
                    title: #"Adjoint, Hermitian, PSD ($G \succeq 0$) & What a "Ghost" Really Is"#,
                    subtitle: "Negative correlations are fine; negative eigenvalues of the Gram matrix are fatal",
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-adjoint-inf",
                            label: "INFINITE-DIMENSIONAL ADJOINT DEFINITION",
                            pieces: [
                                .s("A_star", #"(A^* u)^*"#), .s("v_vec"),
                                .p("="),
                                .s("u_vec", "u^*"), .s("A_op", #"(A v)"#)
                            ],
                            caption: "Works in infinite-dimensional function spaces with zero row/column grid flipping."
                        )),
                        .callout(
                            id: "gotcha-hermitian-ghost",
                            title: #"Hermitian ($A^* = A$) $\neq$ Positive Semidefinite ($G \succeq 0$)"#,
                            accent: .matrix,
                            text: #"1) Hermitian means $A^* = A$, which guarantees ALL eigenvalues are real — they CAN still be negative (e.g., $\mathrm{diag}(1, -2)$). 2) A covariance matrix with negative off-diagonal correlations like $[1, -0.8; -0.8, 1]$ has eigenvalues $1.8$ and $0.2$, so it IS strictly positive definite! 3) A physics "ghost" simply means the inner-product Gram matrix $G$ has a negative eigenvalue $\lambda < 0$, failing $G \succeq 0$."#
                        ),
                        .equation(InteractiveEquation(
                            id: "eq-gram-psd",
                            label: "GRAM POSITIVE SEMIDEFINITENESS (GHOST-FREE)",
                            pieces: [
                                .s("G_gram"), .s("psd_rel"), .t("   iff   "),
                                .s("v_star"), .s("G_gram"), .s("v_vec"), .p(#"\ge 0"#),
                                .t("   (all "), .s("lambda_eig"), .p(#"\ge 0"#), .t(")")
                            ]
                        )),
                        .widget(id: "w-psd", spec: .psdGram())
                    ]
                ),
                NoteCard(
                    id: "svd-norms-kron",
                    title: "Singular Values, Operator vs. Nuclear Norm & Kronecker Product",
                    subtitle: "Ellipsoid semi-axes of a linear map and subsystem composition",
                    blocks: [
                        .prose(
                            id: "svd-prose",
                            text: #"An $m \times n$ matrix $B$ has $\min(m, n)$ non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ — geometrically the half-axes (semi-axes) of the ellipsoid $\{B v : \|v\|_2 = 1\}$."#
                        ),
                        .equation(InteractiveEquation(
                            id: "eq-svd-norms",
                            label: "THREE SINGULAR-VALUE NORMS",
                            pieces: [
                                .s("op_norm"), .p(#"= \sup_{\|v\|_2=1}\|Bv\|_2 ="#), .s("sigma_sv", #"\sigma_1"#),
                                .t("   |   "),
                                .s("hs_norm"), .p(#"= \sqrt{\sum_k \sigma_k^2}"#),
                                .t("   |   "),
                                .s("nuc_norm"), .p(#"= \sum_k"#), .s("sigma_sv")
                            ]
                        )),
                        .widget(id: "w-svd", spec: .svdEllipsoid()),
                        .equation(InteractiveEquation(
                            id: "eq-kron-ex",
                            label: #"KRONECKER / TENSOR PRODUCT ($m \cdot n$ DIMENSIONS)"#,
                            pieces: [
                                .s("A_op"), .s("kron_prod"), .p("B ="),
                                .p(#"\begin{pmatrix} a_{11}B & a_{12}B \\ a_{21}B & a_{22}B \end{pmatrix}"#),
                                .p(#"\in"#), .mat(rows: "m_rows", rowsLatex: "4", cols: "n_cols", colsLatex: "4")
                            ],
                            caption: #"For two independent coin distributions $p=(0.3, 0.7)^{\mathsf{T}}$ and $q=(0.4, 0.6)^{\mathsf{T}}$, $p \otimes q = (0.12, 0.18, 0.28, 0.42)^{\mathsf{T}}$ is their joint probability vector."#
                        ))
                    ]
                )
            ]
        ),

        // CHAPTER 3
        NoteChapter(
            id: "divergence-si-units",
            title: "Divergence & SI Units",
            icon: "ruler",
            summary: #"Vector vs. probability divergence, complete base SI units ($\mathrm{kg}, \mathrm{m}, \mathrm{s}, \mathrm{K}$), and the interactive $4 \times 4$ Stress-Energy matrix."#,
            cards: [
                NoteCard(
                    id: "divergences",
                    title: "Vector Divergence vs. KL Divergence vs. Wasserstein Distance",
                    subtitle: "Unrelated concepts sharing one overloaded word",
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-gauss-div",
                            label: "GRAVITATIONAL FLUX DIVERGENCE",
                            pieces: [
                                .s("div_vec"), .p("="),
                                .p(#"-4\pi"#), .s("G_N"), .p(#"\rho"#),
                                .unit(#"\mathrm{m}\cdot\mathrm{s}^{-2}\cdot\mathrm{m}^{-1} = \mathrm{s}^{-2}"#)
                            ],
                            caption: #"Gravity pulls inward toward mass density $\rho > 0$, so outward flux per volume ($\nabla\cdot\mathbf{g}$) is negative!"#
                        )),
                        .bullets(
                            id: "div-list",
                            items: [
                                #"KL Divergence ($D_{\mathrm{KL}}$): asymmetric discrepancy on probability distributions ($D_{\mathrm{KL}}(P\|Q) \neq D_{\mathrm{KL}}(Q\|P)$, fails triangle inequality)."#,
                                #"Wasserstein ($W_p$) & Total Variation: true symmetric metric distances (symmetric + triangle inequality holds)."#
                            ]
                        ),
                        .widget(id: "w-div", spec: .divergenceField())
                    ]
                ),
                NoteCard(
                    id: "si-table-card",
                    title: "Fundamental Constants in Exact Base SI Units",
                    subtitle: "Hover or click any row symbol for its role and common pitfalls",
                    blocks: [
                        .siTable(
                            id: "si-base-table",
                            rows: [
                                SIUnitRow(id: "r-gn", symbolID: "G_N", latex: "G_N", quantity: "Newton constant", value: "6.6743e-11", baseUnitsLatex: #"m^3 \cdot kg^{-1} \cdot s^{-2}"#),
                                SIUnitRow(id: "r-c", symbolID: "c_light", latex: "c", quantity: "Speed of light", value: "2.9979e8", baseUnitsLatex: #"m \cdot s^{-1}"#),
                                SIUnitRow(id: "r-hb", symbolID: "hbar", latex: #"\hbar"#, quantity: #"Reduced Planck constant ($\mathrm{J}\cdot\mathrm{s}$)"#, value: "1.0546e-34", baseUnitsLatex: #"kg \cdot m^2 \cdot s^{-1}"#),
                                SIUnitRow(id: "r-lp2", symbolID: "l_P2", latex: #"\ell_P^2"#, quantity: #"Planck area ($G_N \hbar / c^3$)"#, value: "2.612e-70", baseUnitsLatex: #"m^2"#),
                                SIUnitRow(id: "r-g", symbolID: "g_coup", latex: "g", quantity: #"Dimensionless coupling $\ell_P^2 / L^2$"#, value: "varies (L)", baseUnitsLatex: "1"),
                                SIUnitRow(id: "r-kb", symbolID: "k_B", latex: "k_B", quantity: #"Boltzmann constant ($\mathrm{J}/\mathrm{K}$)"#, value: "1.3806e-23", baseUnitsLatex: #"kg \cdot m^2 \cdot s^{-2} \cdot K^{-1}"#),
                                SIUnitRow(id: "r-T", symbolID: "T_temp", latex: "T", quantity: "Temperature", value: "varies", baseUnitsLatex: "K"),
                                SIUnitRow(id: "r-beta", symbolID: "beta_therm", latex: #"\beta"#, quantity: #"Inverse thermal energy $1/(k_B T)$"#, value: "varies", baseUnitsLatex: #"kg^{-1} \cdot m^{-2} \cdot s^2"#),
                                SIUnitRow(id: "r-A", symbolID: "A_area", latex: "A", quantity: "Boundary / horizon area", value: "varies", baseUnitsLatex: #"m^2"#)
                            ]
                        ),
                        .prose(
                            id: "beta-h-note",
                            text: #"Sanity check: $[\beta] = \mathrm{J}^{-1}$ and $[H] = \mathrm{J} = \mathrm{kg}\cdot\mathrm{m}^2\cdot\mathrm{s}^{-2}$, so $\beta H$ inside $\exp(-\beta H)$ is strictly dimensionless."#
                        )
                    ]
                ),
                NoteCard(
                    id: "stress-energy-card",
                    title: #"The $4 \times 4$ Stress-Energy Matrix $T_{\mu\nu}$"#,
                    subtitle: #"Hover or click any of the 16 entries — every single entry shares base units $\mathrm{kg}\cdot\mathrm{m}^{-1}\cdot\mathrm{s}^{-2} = \mathrm{Pa}$"#,
                    blocks: [
                        .stressEnergyMatrix(id: "tmunu-grid")
                    ]
                )
            ]
        ),

        // CHAPTER 4
        NoteChapter(
            id: "curvature-moments-gauss",
            title: "Curvature & Moments",
            icon: "cube.transparent",
            summary: #"Riemann as a $6 \times 6$ operator, Ricci vs. Weyl split, spatial moments ($M, \mathbf{P}, Q_{ij}$) vs. multipoles, and Gauss's law dressing."#,
            cards: [
                NoteCard(
                    id: "riemann-ricci-weyl",
                    title: #"Riemann ($6 \times 6$ Operator on 2-Planes), Ricci ($10$) & Weyl ($10$)"#,
                    subtitle: #"Why 3D has zero gravitational waves and why the $10 + 10$ split is physical"#,
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-planes",
                            label: #"COORDINATE 2-PLANES IN $D$ DIMENSIONS ($D$ CHOOSE $2$)"#,
                            pieces: [
                                .s("choose_D2"), .p(#"= \frac{D(D-1)}{2} \implies 1\,(2\mathrm{D}),\; 3\,(3\mathrm{D}),\; 6\,(4\mathrm{D})"#)
                            ]
                        )),
                        .equation(InteractiveEquation(
                            id: "eq-riemann-mat",
                            label: #"4D RIEMANN CURVATURE MATRIX (SYMMETRIC $6 \times 6$)"#,
                            pieces: [
                                .s("R_riemann"), .p(#"= \begin{pmatrix} E_{3\times 3} & B_{3\times 3} \\ B_{3\times 3}^{\mathsf{T}} & F_{3\times 3} \end{pmatrix} \in"#),
                                .mat(field: "R_field", fieldLatex: #"\mathbb{R}"#, rows: "m_rows", rowsLatex: "6", cols: "n_cols", colsLatex: "6")
                            ],
                            caption: #"Symmetric $6 \times 6$ has $21$ entries; $1$ Bianchi identity ($\mathrm{Tr}(B) = 0$) leaves $20$ independent numbers: $10$ Ricci $+ 10$ Weyl."#
                        )),
                        .bullets(
                            id: "curvature-bullets",
                            items: [
                                #"Why Weyl $= 0$ in 3D: In 3D there are $\binom{3}{2} = 3$ planes, so $\mathcal{R}$ is symmetric $3 \times 3$ ($\frac{3\cdot 4}{2} = 6$ numbers). The symmetric $3\times 3$ Ricci matrix ALSO has $6$ numbers, leaving $6 - 6 = 0$ Weyl components — 3D empty space is always flat!"#,
                                #"Why 4D splits $20 = 10\text{ Ricci} + 10\text{ Weyl}$: Einstein's equation locks all $10$ Ricci numbers directly to local matter $T_{\mu\nu}$ (so in vacuum $T_{\mu\nu} = 0$, Ricci $= 0$). The $10$ Weyl numbers carry volume-preserving tidal stretch-and-squish and gravitational waves through empty vacuum."#
                            ]
                        )
                    ]
                ),
                NoteCard(
                    id: "spatial-moments",
                    title: #"Spatial Moments Inside $\mathrm{Ball}(R)$ & Gauss's Law Dressing"#,
                    subtitle: "Replacing \"multipoles\" and \"overlap defects\" with moment expansions & causality",
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-moments",
                            label: #"FAR-FIELD $1/r$ KERNEL EXPANSION"#,
                            pieces: [
                                .s("Phi_grav"), .p("="), .p("-"), .s("G_N"),
                                .p(#"\left(\frac{M}{r} + \frac{\mathbf{P}\cdot\hat{r}}{r^2} + \frac{1}{2}\sum_{i,j}\frac{Q_{ij}\hat{r}_i\hat{r}_j}{r^3} + \cdots\right)"#),
                                .unit(#"\mathrm{m}^2\cdot\mathrm{s}^{-2}"#)
                            ]
                        )),
                        .bullets(
                            id: "moment-bullets",
                            items: [
                                #"Unnormalized harmonic moments: $M$ ($\ell=0$, $2^0=1$ pole) is total mass; $\mathbf{P}$ ($\ell=1$, $2^1=2$ poles) is unnormalized center-of-mass; trace-free $Q_{ij}$ ($\ell=2$, $2^2=4$ poles) matches covariance minus its trace. Parity symmetry $\rho(-x)=\rho(x)$ kills all odd $\ell = 1, 3, 5\dots$, making $\ell=4$ ($2^4=16$ poles) the first nonzero leakage once $\ell=0,2$ match."#,
                                #"Gauss's law & zero faster-than-light paradox: Every legal initial state $v_j \otimes w_j$ satisfies $\nabla\cdot\mathbf{g} = -4\pi G_N \rho$ at $t=0$. A local gate inside $\mathrm{Ball}(R)$ flips $v_0 \mapsto v_1$ without touching $w_0$ outside the light cone, landing on $v_1 \otimes w_0$ with mismatch $1 - |w_1^* w_0| = O(\sqrt{g})$."#
                            ]
                        )
                    ]
                )
            ]
        ),

        // CHAPTER 5
        NoteChapter(
            id: "foundations-packing",
            title: "Foundations & Packing",
            icon: "function",
            summary: #"Perturbation theory limits, Type $\mathrm{II}_1$ direct-limit trace, noncommutative measure theory, and the $q\sqrt{N} \le C$ packing bound."#,
            cards: [
                NoteCard(
                    id: "perturbation-vs-exact",
                    title: #"Why Perturbation Theory Fails at $e^{-1/g}$ & Non-Perturbative Tools"#,
                    subtitle: #"Taylor series around $g = 0$ is a falsification filter, never a final proof"#,
                    blocks: [
                        .callout(
                            id: "pert-callout",
                            title: "Taylor Expansion Blind Spots",
                            accent: .constant,
                            text: #"Perturbation theory is literally a Taylor series around $g = 0$. Every derivative of $e^{-1/g}$ at $g = 0^+$ vanishes, so black-hole microstate counts ($e^{1/g}$) are $100\%$ invisible to all finite orders. In EXP-070 and EXP-071, nonperturbative_all_orders_remainder_proved stays locked to false."#
                        ),
                        .prose(
                            id: "noncomm-prose",
                            text: #"By Gelfand-Naimark, every commutative von Neumann algebra IS classical $L^\infty(\Omega, \Sigma, \mu)$. Kochen-Specker and Bell prove non-commuting observables ($AB \neq BA$) cannot live on a single classical set $\Omega$, so noncommutative measure theory lifts Boolean subsets $E \subseteq \Omega$ to orthogonal projections $P^2 = P = P^*$ and replaces observers/clocks with invariant subalgebras under time-translation (crossed products)."#
                        )
                    ]
                ),
                NoteCard(
                    id: "type-ii1-trace",
                    title: #"Type $\mathrm{II}_1$ Normalized Trace Without Dividing $\infty / \infty$"#,
                    subtitle: #"Direct-limit invariance on $2^n \times 2^n \to 2^{n+1} \times 2^{n+1}$ block embeddings"#,
                    blocks: [
                        .equation(InteractiveEquation(
                            id: "eq-ii1-trace",
                            label: "CONSTANT NORMALIZED TRACE AT EVERY FINITE STEP",
                            pieces: [
                                .s("tau_trace", #"\tau_{n+1}"#), .p(#"\begin{pmatrix} A & 0 \\ 0 & A \end{pmatrix} = \frac{1}{2^{n+1}}\left(2\mathrm{Tr}_{2^n} A\right) ="#),
                                .s("tau_trace", #"\tau_n"#), .p("("), .s("A_op"), .p(")"),
                                .t("   =>   "),
                                .s("tau_trace"), .p("(I) = 1")
                            ],
                            caption: #"Unlike Type $\mathrm{I}_\infty = B(\mathcal{H})$ (where no finite trace exists), $\tau$ stays identical at every finite $n$ and extends uniquely by continuity."#
                        ))
                    ]
                ),
                NoteCard(
                    id: "bessel-packing-card",
                    title: "Compact Ellipsoid Packing Bound & Area-Law Bit Ceiling",
                    subtitle: #"Why finite nuclear norm $C = \sum_k \sigma_k$ caps orthogonal state fidelity at $q \le C / \sqrt{N}$"#,
                    blocks: [
                        .prose(
                            id: "compact-prose",
                            text: #"A continuous wave in a bounded $\mathrm{Ball}(R)$ under the finite-energy damping semigroup $e^{-\beta H}$ forms a compact operator whose eigenvalues automatically discretize ($\sigma_k \to 0$)."#
                        ),
                        .equation(InteractiveEquation(
                            id: "eq-packing",
                            label: "BESSEL / CAUCHY-SCHWARZ PACKING BOUND",
                            pieces: [
                                .s("N_states"), .s("q_fid", "q^2"), .p(#"\le \sum_{j=1}^N \|T^* e_j\|_2^2 \le \sum_{k=1}^\infty \sigma_k^2 \le"#),
                                .s("C_nuc", "C^2"),
                                .p(#"\implies"#),
                                .s("q_fid"), .p(#"\le"#), .p(#"\frac{C}{\sqrt{N}}"#)
                            ],
                            caption: #"With $C = 1000$: $1$ qubit ($N = 2^1 = 2$) allows $C / \sqrt{2} = 707 \gg 1$; $100$ bits ($N = 2^{100}$) collapses overlap $q \le 8.9 \times 10^{-13}$."#
                        )),
                        .widget(id: "w-pack", spec: .packingBound()),
                        .equation(InteractiveEquation(
                            id: "eq-bh-bits",
                            label: "BEKENSTEIN-HAWKING CAPACITY CEILING",
                            pieces: [
                                .s("k_bits"), .p("="), .p(#"\frac{A}{4\,\ell_P^2\,\ln 2}"#),
                                .unit("bits")
                            ],
                            caption: #"Raising energy to grow $C$ collapses the region into a black hole once energy exceeds $R c^2 / (2 G_N)$, capping bits by surface area $A$."#
                        )),
                        .callout(
                            id: "emergent-callout",
                            title: "Emergent Spacetime Working Hypothesis",
                            accent: .geometry,
                            text: #"Smooth 4D manifolds ($\mathrm{dS}_4$, $\mathrm{AdS}_4$) are macroscopic approximations (like fluid pressure from molecules), not fundamental bedrock. Wave 47 verifies weak-field compatibility so Wave 48 can build strictly from manifold-free operator algebras."#
                        )
                    ]
                )
            ]
        )
    ]
}
