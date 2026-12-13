// The wave models as a client of the FFT core.
//
// This file is a template, appended to FFTCore.metal. A model's Metal snippet
// is spliced in below the model contract and the result is compiled once per
// model, so the physics is inlined into the FFT kernels.
//
// One split step of the linear operator is one round trip through k-space.
// The nonlinear phase rides along on the first load and, at the end of a
// frame, on the last store.

enum : uint {
    WL_LOAD_NONLINEAR  = 1u,
    WL_LOAD_AUX_SOURCE = 2u,
    WL_STORE_NONLINEAR = 4u,
    WL_KOP_LINEAR      = 8u,
    WL_KOP_AUX_FILTER  = 16u,
    WL_DIAG_GRADIENT   = 32u,
    WL_DIAG_DENSITY    = 64u
};

#define WL_SPECTRUM_BINS 48u
#define WL_K_COLUMNS (WL_SPECTRUM_BINS + 2u)

struct WLDiag {
    float invBinWidth;
    float gradientWeight;
    uint flags;
    float highK2;   // |k|^2 above which power counts as grid-scale
};

struct WLSeed {
    uint kind;
    uint seed;
    float noiseScale;
    uint pad;
};

struct WLPoke {
    float4 center;
    float width;
    float amplitude;
    float phaseKick;
    float pad;
};

// ---------------------------------------------------------------------------
// Model contract. `c` holds the model's coefficients: integrated over the
// stage's time interval where a function returns a phase, instantaneous where
// it returns an energy density.
//
//   float  wl_linear_phase(float k2, constant float* c)
//   float  wl_nonlinear(float rho, float r2, float aux, constant float* c)
//   float  wl_potential_density(float rho, float r2, float aux, constant float* c)
//   float  wl_seed_spectrum(float k2, uint kind, constant float* s)
//   float2 wl_seed_field(float4 x, float2 noise, uint kind, constant float* s, constant WLLattice& L)
//
// A model with a non-local field (gravity) also defines WL_USES_AUX and
//   float wl_aux_source(float rho, constant float* c)
//   float wl_aux_filter(float k2, constant float* c)
// ---------------------------------------------------------------------------

// WAVELAB_MODEL_SOURCE

#ifndef WL_USES_AUX
static inline float wl_aux_source(float rho, constant float* c) { return 0.0f; }
static inline float wl_aux_filter(float k2, constant float* c) { return 0.0f; }
#define WL_AUX(buffer, index) 0.0f
#else
#define WL_AUX(buffer, index) (buffer)[index].x
#endif

static inline float2 wl_apply_nonlinear(float2 v, uint flat, float aux, constant WLLattice& L, constant float* c) {
    return wl_rotate(v, wl_nonlinear(dot(v, v), wl_r2(flat, L), aux, c));
}

static inline float2 wl_on_load(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) {
    if (flags & WL_LOAD_NONLINEAR) return wl_apply_nonlinear(v, flat, WL_AUX(aux, flat), L, c);
    if (flags & WL_LOAD_AUX_SOURCE) return float2(wl_aux_source(dot(v, v), c), 0.0f);
    return v;
}

static inline float2 wl_on_kspace(float2 v, uint flat, constant WLLattice& L, uint flags, constant float* c) {
    if (flags & WL_KOP_LINEAR) return wl_rotate(v, -wl_linear_phase(wl_k2_spectral(flat, L), c));
    if (flags & WL_KOP_AUX_FILTER) return v * wl_aux_filter(wl_k2_spectral(flat, L), c);
    return v;
}

static inline float2 wl_on_store(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) {
    return (flags & WL_STORE_NONLINEAR) ? wl_apply_nonlinear(v, flat, WL_AUX(aux, flat), L, c) : v;
}

// ---------------------------------------------------------------------------
// 1. Standalone nonlinear pass (models with a non-local field, end of frame).
// ---------------------------------------------------------------------------
kernel void wl_nonlinear_pass(
    device float2* psi [[buffer(0)]],
    device const float2* auxField [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant float* cLoad [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    psi[gid] = wl_apply_nonlinear(psi[gid], gid, WL_AUX(auxField, gid), L, cLoad);
}

// ---------------------------------------------------------------------------
// 2. Diagnostics in x: per-256-block (mass, potential energy, max |psi|).
// ---------------------------------------------------------------------------
kernel void wl_diag_xspace(
    device const float2* psi [[buffer(0)]],
    device float4* partialOut [[buffer(1)]],
    device const float2* auxField [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant float* cRates [[buffer(5)]],
    constant WLDiag& D [[buffer(8)]],
    device float* potentialDensity [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float sMass[256];
    threadgroup float sPot[256];
    threadgroup float sMax[256];

    float mass = 0.0f;
    float pot = 0.0f;
    float amp = 0.0f;
    if (gid < L.total) {
        const float2 v = psi[gid];
        mass = dot(v, v);
        amp = sqrt(mass);
        pot = wl_potential_density(mass, wl_r2(gid, L), WL_AUX(auxField, gid), cRates);
        if (D.flags & WL_DIAG_DENSITY) {
            potentialDensity[gid] = pot;
        }
    }
    sMass[tid] = mass;
    sPot[tid] = pot;
    sMax[tid] = amp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sMass[tid] += sMass[tid + stride];
            sPot[tid] += sPot[tid + stride];
            sMax[tid] = max(sMax[tid], sMax[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        partialOut[tgId] = float4(sMass[0], sPot[0], sMax[0], 0.0f);
    }
}

// ---------------------------------------------------------------------------
// 3. Diagnostics in k: transform the last axis and reduce in place. One row
//    per fiber: kinetic energy sum, power at grid scale, then a radial
//    histogram of |psi_k|^2. In 1D it also writes the gradient energy density.
// ---------------------------------------------------------------------------
kernel void wl_diag_kspace(
    device const float2* src [[buffer(0)]],
    device float* rows [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLPass& P [[buffer(4)]],
    constant float* cRates [[buffer(5)]],
    constant float2* twiddle [[buffer(7)]],
    constant WLDiag& D [[buffer(8)]],
    device float* gradientDensity [[buffer(9)]],
    threadgroup float2* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    const WLFiber F = wl_fiber(P, tid, tgId);
    const uint i0 = F.t;
    const uint i1 = F.t + F.halfM;
    const uint M = F.halfM << 1;

    shared[F.offset + i0] = src[F.base + i0 * F.stride];
    shared[F.offset + i1] = src[F.base + i1 * F.stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WL_FORWARD_STAGES(F, P)

    if (F.t == 0) {
        float kinetic = 0.0f;
        float high = 0.0f;
        float histogram[WL_SPECTRUM_BINS];
        for (uint b = 0; b < WL_SPECTRUM_BINS; ++b) histogram[b] = 0.0f;
        for (uint p = 0; p < M; ++p) {
            const float2 v = shared[F.offset + p];
            const float power = dot(v, v);
            const float k2 = wl_k2_spectral(F.base + p * F.stride, L);
            kinetic += wl_linear_phase(k2, cRates) * power;
            if (k2 > D.highK2) high += power;
            const uint bin = uint(sqrt(k2) * D.invBinWidth);
            if (bin < WL_SPECTRUM_BINS) histogram[bin] += power;
        }
        const uint row = F.fiber * WL_K_COLUMNS;
        rows[row] = kinetic;
        rows[row + 1u] = high;
        for (uint b = 0; b < WL_SPECTRUM_BINS; ++b) rows[row + 2u + b] = histogram[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (D.flags & WL_DIAG_GRADIENT) {
        // Spectral derivative along the axis: multiply by i k, transform back.
        const float dk = 2.0f * M_PI_F / L.length[0];
        const uint p[2] = { i0, i1 };
        for (uint j = 0; j < 2; ++j) {
            const uint m = wl_bitrev(p[j], F.logM);
            const float k = (m < F.halfM) ? float(m) * dk : ((m == F.halfM) ? 0.0f : (float(m) - float(M)) * dk);
            const float2 v = shared[F.offset + p[j]];
            shared[F.offset + p[j]] = float2(-k * v.y, k * v.x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        WL_INVERSE_STAGES(F, P)

        const float2 d0 = shared[F.offset + i0] * P.scale;
        const float2 d1 = shared[F.offset + i1] * P.scale;
        gradientDensity[F.base + i0 * F.stride] = D.gradientWeight * dot(d0, d0);
        gradientDensity[F.base + i1 * F.stride] = D.gradientWeight * dot(d1, d1);
    }
}


// ---------------------------------------------------------------------------
// 4. Initial conditions on the GPU. A seed is a deterministic field of x, plus
//    an optional isotropic random field built in k-space from the model's
//    power spectrum and transformed back.
// ---------------------------------------------------------------------------
kernel void wl_seed_noise(
    device float2* spectrum [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLSeed& S [[buffer(4)]],
    constant float* s [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float k2 = wl_k2_spectral(gid, L);
    const float envelope = (k2 > 0.0f) ? wl_seed_spectrum(k2, S.kind, s) : 0.0f;
    const uint h1 = wl_pcg(gid ^ (S.seed * 0x9E3779B9u));
    const uint h2 = wl_pcg(h1 + 0x85EBCA6Bu);
    const float u1 = (float(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float u2 = float(h2 >> 8) * (1.0f / 16777216.0f);
    const float radius = envelope * sqrt(-2.0f * log(u1));
    float c;
    const float sn = sincos(2.0f * M_PI_F * u2, c);
    spectrum[gid] = radius * float2(c, sn);
}

kernel void wl_seed_compose(
    device const float2* noise [[buffer(0)]],
    device float2* psi [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLSeed& S [[buffer(4)]],
    constant float* s [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 eta = (S.noiseScale != 0.0f) ? noise[gid] * S.noiseScale : float2(0.0f);
    psi[gid] = wl_seed_field(wl_position(gid, L), eta, S.kind, s, L);
}

// ---------------------------------------------------------------------------
// 5. Interactive pulse: add a Gaussian bump aligned with the local phase.
// ---------------------------------------------------------------------------
kernel void wl_poke(
    device float2* psi [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLPoke& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float4 x = wl_position(gid, L);
    float dist2 = 0.0f;
    for (uint d = 0; d < L.rank; ++d) {
        float delta = x[d] - K.center[d];
        delta -= L.length[d] * round(delta / L.length[d]);
        dist2 += delta * delta;
    }
    const float envelope = K.amplitude * exp(-0.5f * dist2 / (K.width * K.width));
    const float2 v = psi[gid];
    const float2 unit = v / max(length(v), 1e-4f);
    psi[gid] = v + envelope * wl_rotate(unit, K.phaseKick);
}
