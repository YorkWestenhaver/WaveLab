// High-order spectral water waves as a client of the FFT core, appended after
// OceanSpectrum.metal, which defines the state A(k) and its starting values.
//
// Potential flow under a free surface, in Zakharov's variables: the height
// eta and the velocity potential at the surface phi. With W the vertical
// velocity at the surface,
//
//     eta_t = (1 + |grad eta|^2) W - grad phi . grad eta
//     phi_t = -g eta - |grad phi|^2 / 2 + (1 + |grad eta|^2) W^2 / 2.
//
// W comes from the expansion of West et al. (1987) and Dommermuth and Yue
// (1987) in powers of the height, kept to order M = 3 with West's consistent
// truncation. Written with K = |D| tanh(h |D|), the linear map from phi to W
// on flat water, and W1 = K phi, that is
//
//     eta_t = W1 + K[eta (K(eta W1) - W1) + eta^2 lap(phi) / 2] + lap(eta^2 W1 / 2) - div(eta grad phi)
//     phi_t = -g eta - |grad phi|^2 / 2 + W1^2 / 2 - W1 K(eta W1) - eta W1 lap(phi),
//
// the equations of motion of the Hamiltonian H = (g eta^2 + phi eta_t) / 2
// averaged over the box, which they therefore conserve. Below, T is the
// bracket K acts on and N the nonlinear part of phi_t.
//
// The state is the ocean's: A(k) = eta_k + i psi_k with psi = (omega / g) phi,
// so the linear part of both equations is one rotation, A_t = -i omega A, and
// two real fields ride in one complex one. Every transform here carries two
// real fields the same way.
//
// One evaluation of the right-hand side is seven transforms: three from the
// state to (eta, W1), grad phi and lap phi; one forward of the products of eta
// and W1; one back for K(eta W1); two forward for the cubic terms and the
// flux. Every product is formed in the load hook of the transform that
// consumes it, and the fields sit side by side in one buffer so a hook can
// reach them all.
//
// Dealiasing: the state is confined to wavenumbers below half the grid's
// Nyquist limit (the 2 / (M + 1) rule for M = 3). A product of three such
// fields then aliases only outside that band, where it is discarded. The
// solver may keep less than that band, never more.

// The fields of the work buffer, each one lattice long.
enum : uint {
    HOS_SURFACE = 0u,    // eta + i W1
    HOS_VELOCITY = 1u,   // phi_x + i phi_y, then the spectrum of eta grad phi
    HOS_LAPLACIAN = 2u,  // lap phi
    HOS_PRODUCTS = 3u,   // spectrum of eta W1 + i eta^2 W1 / 2
    HOS_CUBIC = 4u,      // K(eta W1), then the spectrum of T + i N with T, N below
    HOS_SLOPE = 5u       // eta_x + i eta_y, for the picture only
};

// What the load hook does, as WLPass.flags. Its coefficients are (g, h).
enum : uint {
    HOS_LOAD_SURFACE = 1u,    // k: A -> eta_k + i K phi_k
    HOS_LOAD_VELOCITY = 2u,   // k: A -> i (kx + i ky) phi_k
    HOS_LOAD_LAPLACIAN = 3u,  // k: A -> -k^2 phi_k
    HOS_LOAD_SLOPE = 4u,      // k: A -> i (kx + i ky) eta_k
    HOS_LOAD_PRODUCTS = 5u,   // x: (eta, W1) -> eta W1 + i eta^2 W1 / 2
    HOS_LOAD_OPERATOR = 6u,   // k: v -> K v
    HOS_LOAD_CUBIC = 7u,      // x: K(eta W1) -> T + i N
    HOS_LOAD_FLUX = 8u        // x: grad phi -> eta grad phi
};

// Matches HOSUniforms in HOSWavesSolver.swift.
struct HOSParams {
    float gravity;
    float depth;
    float dt;           // the step, negative when time runs backwards
    float damping;      // rate at which the top of the band is damped, 1/s
    uint stage;         // 1...4 of the Runge-Kutta step
    float scale;        // multiplies the state when it is confined to the band
    float invBinWidth;
    float band;         // share of the quarter-lattice band the state keeps, at most 1
};

static inline float2 hos_conj(float2 a) { return float2(a.x, -a.y); }
static inline float2 hos_mul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
static inline float2 hos_times_i(float2 a) { return float2(-a.y, a.x); }

// The two real fields packed in one spectrum c, given its value at -k: the
// spectrum of the real part, and of the imaginary part.
static inline float2 hos_real_part(float2 c, float2 mirror) { return 0.5f * (c + hos_conj(mirror)); }
static inline float2 hos_imag_part(float2 c, float2 mirror) { return -0.5f * hos_times_i(c - hos_conj(mirror)); }

// Square of the wavenumber as a fraction of the top of the kept band, which
// is the share `band` of a quarter of the lattice along each axis.
static inline float hos_band2(float2 k, constant WLLattice& L, float band) {
    const float2 top = band * 0.5f * M_PI_F * float2(L.mask.xy + 1u) / L.length.xy;
    const float2 r = k / top;
    return dot(r, r);
}

static inline float2 wl_on_load(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) {
    if (flags == 0u) return v;
    if (flags == HOS_LOAD_PRODUCTS) {
        const float a = v.x * v.y;
        return float2(a, 0.5f * v.x * a);
    }
    if (flags == HOS_LOAD_FLUX) return aux[HOS_SURFACE * L.total + flat].x * v;
    if (flags == HOS_LOAD_CUBIC) {
        const float2 s = aux[HOS_SURFACE * L.total + flat];
        const float2 u = aux[HOS_VELOCITY * L.total + flat];
        const float lap = aux[HOS_LAPLACIAN * L.total + flat].x;
        const float eta = s.x, w = s.y, nested = v.x;
        return float2(eta * (nested - w) + 0.5f * eta * eta * lap,
                      0.5f * (w * w - dot(u, u)) - w * nested - eta * w * lap);
    }

    // The remaining hooks act in k-space.
    const float2 k = wl_kvec_spectral(flat, L).xy;
    const float kk = length(k);
    if (kk == 0.0f) return (flags == HOS_LOAD_SURFACE) ? float2(v.x, 0.0f) : float2(0.0f);
    const float omega = ocean_frequency(kk, c[0], c[1]);
    if (flags == HOS_LOAD_OPERATOR) return (omega * omega / c[0]) * v;

    // Here v is A(k) and aux the state it belongs to.
    const float2 mirror = aux[wl_mirror_spectral(flat, L)];
    const float2 eta = hos_real_part(v, mirror);
    const float2 iPsi = 0.5f * (v - hos_conj(mirror));   // i psi_k, and phi_k = (g / omega) psi_k
    if (flags == HOS_LOAD_SURFACE) return eta + omega * iPsi;
    if (flags == HOS_LOAD_VELOCITY) return (c[0] / omega) * hos_mul(k, iPsi);
    if (flags == HOS_LOAD_LAPLACIAN) return (kk * kk * c[0] / omega) * hos_times_i(iPsi);
    return hos_mul(hos_times_i(k), eta);
}

static inline float2 wl_on_kspace(float2 v, uint flat, constant WLLattice& L, uint flags, constant float* c) { return v; }
static inline float2 wl_on_store(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) { return v; }

// The nonlinear part of eta_t at k, from the three spectra one evaluation of
// the right-hand side leaves in the work buffer, and that of phi_t.
struct HOSRate {
    float2 eta;
    float2 phi;
};

static inline HOSRate hos_rate(device const float2* work, uint site, float2 k, float omega, float gravity, constant WLLattice& L) {
    const uint mirror = wl_mirror_spectral(site, L);
    const float2 flux = work[HOS_VELOCITY * L.total + site], fluxM = work[HOS_VELOCITY * L.total + mirror];
    const float2 products = work[HOS_PRODUCTS * L.total + site], productsM = work[HOS_PRODUCTS * L.total + mirror];
    const float2 cubic = work[HOS_CUBIC * L.total + site], cubicM = work[HOS_CUBIC * L.total + mirror];
    const float2 divergence = hos_times_i(k.x * hos_real_part(flux, fluxM) + k.y * hos_imag_part(flux, fluxM));
    HOSRate rate;
    rate.eta = (omega * omega / gravity) * hos_real_part(cubic, cubicM) - dot(k, k) * hos_imag_part(products, productsM) - divergence;
    rate.phi = hos_imag_part(cubic, cubicM);
    return rate;
}

// ---------------------------------------------------------------------------
// 1. Confine a new state to the kept band, scaled.
// ---------------------------------------------------------------------------
kernel void hos_band_limit(
    device float2* amplitude [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant HOSParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const bool kept = hos_band2(wl_kvec_spectral(gid, L).xy, L, P.band) < 1.0f;
    amplitude[gid] = kept ? P.scale * amplitude[gid] : float2(0.0f);
}

// ---------------------------------------------------------------------------
// 2. One stage of fourth-order Runge-Kutta with the linear part integrated
//    exactly. With E the map over half a step, A -> exp(-(i omega + d) dt / 2) A,
//    and r1...r4 the nonlinear rates at the four stage states,
//
//        s2 = E (A + dt/2 r1)       s3 = E A + dt/2 r2       s4 = E E A + dt E r3
//        A' = E E (A + dt/6 r1) + dt/3 E (r2 + r3) + dt/6 r4.
//
//    A' accumulates in `sum`. d = damping (k / k_top)^16 is the filter. With
//    no waves to interact, A' = E E A: the ocean's rotation, for any step.
// ---------------------------------------------------------------------------
kernel void hos_stage(
    device float2* amplitude [[buffer(0)]],
    device float2* stageState [[buffer(1)]],
    device float2* sum [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant HOSParams& P [[buffer(4)]],
    device const float2* work [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 k = wl_kvec_spectral(gid, L).xy;
    const float band2 = hos_band2(k, L, P.band);
    if (band2 >= 1.0f) {
        if (P.stage < 4u) stageState[gid] = float2(0.0f);
        return;
    }
    const float kk = length(k);
    const float omega = ocean_frequency(kk, P.gravity, P.depth);
    float2 rate = float2(0.0f);
    if (kk > 0.0f) {
        const HOSRate n = hos_rate(work, gid, k, omega, P.gravity, L);
        rate = n.eta + (omega / P.gravity) * hos_times_i(n.phi);
    }
    if (P.stage == 4u) {
        amplitude[gid] = sum[gid] + (P.dt / 6.0f) * rate;
        return;
    }

    // E as quarter turns, a shear rotation and a decay.
    const float band8 = band2 * band2 * band2 * band2;
    const float decay = exp(-0.5f * fabs(P.dt) * P.damping * band8 * band8);
    const float angle = -0.5f * omega * P.dt;
    const float turns = rint(angle * (2.0f / M_PI_F));
    float cosine;
    const float sine = sincos(fma(-turns, M_PI_2_F, angle), cosine);
    const float shear = sine / (1.0f + cosine);
    #define HOS_HALF(v) (decay * wl_quarter_turns(wl_shear_rotate(v, shear, sine), int(turns)))

    const float2 a = amplitude[gid];
    if (P.stage == 1u) {
        stageState[gid] = HOS_HALF(a + (0.5f * P.dt) * rate);
        const float2 midway = HOS_HALF(a + (P.dt / 6.0f) * rate);
        sum[gid] = HOS_HALF(midway);
    } else if (P.stage == 2u) {
        stageState[gid] = HOS_HALF(a) + (0.5f * P.dt) * rate;
        sum[gid] += (P.dt / 3.0f) * HOS_HALF(rate);
    } else {
        const float2 midway = HOS_HALF(a);
        const float2 moved = HOS_HALF(rate);
        stageState[gid] = HOS_HALF(midway) + P.dt * moved;
        sum[gid] += (P.dt / 3.0f) * moved;
    }
    #undef HOS_HALF
}

// ---------------------------------------------------------------------------
// 3. The picture and the x-space sums. Each site becomes (height, 0, 0,
//    foam): the height already holds the sharpened crests, so nothing is
//    shifted sideways, and foam marks where the surface is steep. Per 256-site
//    block: (sum of height squared, highest crest, steepest slope squared,
//    fastest surface speed squared).
// ---------------------------------------------------------------------------
kernel void hos_pack(
    device const float2* work [[buffer(0)]],
    device float4* surface [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    device float4* partialOut [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float sSquare[256];
    threadgroup float sCrest[256];
    threadgroup float sSlope[256];
    threadgroup float sSpeed[256];

    float eta = 0.0f;
    float slope2 = 0.0f;
    float speed2 = 0.0f;
    if (gid < L.total) {
        const float2 s = work[HOS_SURFACE * L.total + gid];
        const float2 u = work[HOS_VELOCITY * L.total + gid];
        const float2 grad = work[HOS_SLOPE * L.total + gid];
        eta = s.x;
        slope2 = dot(grad, grad);
        speed2 = dot(u, u) + s.y * s.y;
        surface[gid] = float4(eta, 0.0f, 0.0f, saturate((sqrt(slope2) - 0.30f) * 5.0f));
    }
    sSquare[tid] = eta * eta;
    sCrest[tid] = eta;
    sSlope[tid] = slope2;
    sSpeed[tid] = speed2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sSquare[tid] += sSquare[tid + stride];
            sCrest[tid] = max(sCrest[tid], sCrest[tid + stride]);
            sSlope[tid] = max(sSlope[tid], sSlope[tid + stride]);
            sSpeed[tid] = max(sSpeed[tid], sSpeed[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        partialOut[tgId] = float4(sSquare[0], sCrest[0], sSlope[0], sSpeed[0]);
    }
}

// ---------------------------------------------------------------------------
// 4. The k-space sums, one row of the lattice per thread: total |A|^2, the
//    kinetic energy (phi eta_t) / 2 by Parseval, then |A|^2 in the ocean's
//    shells of |k|. `wl_reduce_rows` sums the rows.
// ---------------------------------------------------------------------------
#define HOS_COLUMNS (OCEAN_BINS + 2u)

kernel void hos_spectrum_rows(
    device const float2* amplitude [[buffer(0)]],
    device float* rows [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant HOSParams& P [[buffer(4)]],
    device const float2* work [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row > L.mask[1]) return;
    float total = 0.0f;
    float kinetic = 0.0f;
    float histogram[OCEAN_BINS];
    for (uint b = 0; b < OCEAN_BINS; ++b) histogram[b] = 0.0f;
    for (uint x = 0; x <= L.mask[0]; ++x) {
        const uint site = (row << L.shift[1]) | x;
        const float2 k = wl_kvec_spectral(site, L).xy;
        const float kk = length(k);
        if (kk == 0.0f || hos_band2(k, L, P.band) >= 1.0f) continue;
        const float2 a = amplitude[site];
        const float power = dot(a, a);
        total += power;
        const uint bin = uint(kk * P.invBinWidth);
        if (bin < OCEAN_BINS) histogram[bin] += power;

        const float omega = ocean_frequency(kk, P.gravity, P.depth);
        const float2 iPsi = 0.5f * (a - hos_conj(amplitude[wl_mirror_spectral(site, L)]));
        const float2 rate = hos_rate(work, site, k, omega, P.gravity, L).eta;
        // Re(conj(phi_k) (K phi_k + rate)) / 2 with phi_k = -i (g / omega) i psi_k.
        kinetic += 0.5f * P.gravity * (dot(iPsi, iPsi) + (iPsi.y * rate.x - iPsi.x * rate.y) / omega);
    }
    const uint base = row * HOS_COLUMNS;
    rows[base] = total;
    rows[base + 1u] = kinetic;
    for (uint b = 0; b < OCEAN_BINS; ++b) rows[base + 2u + b] = histogram[b];
}
