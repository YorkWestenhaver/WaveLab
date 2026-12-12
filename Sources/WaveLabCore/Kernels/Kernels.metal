#include <metal_stdlib>
using namespace metal;

// WaveLabCore compute kernels.
//
// This file is a template. A model's Metal snippet is spliced in below the
// model contract and the result is compiled once per model, so the physics is
// inlined into the FFT kernels and costs no extra memory pass.
//
// Layout conventions
//   The field is a flat array of complex values. Every axis extent is a power
//   of two, so the coordinate along axis d is (flat >> shift[d]) & mask[d].
//   Wavenumbers and positions are computed from the index; no k or r tables.
//
// One split step of the linear operator on a rank-r lattice costs 2r - 1
// passes over memory: r - 1 forward axes, one fused pass that transforms the
// last axis, applies the k-space operator and transforms back, and r - 1
// inverse axes. The nonlinear phase rides along on the first load and, at the
// end of a frame, on the last store.
//
// Round-off
//   A forward pass is decimation in frequency and leaves its axis in
//   bit-reversed order; an inverse pass is decimation in time and undoes it
//   butterfly by butterfly. Every complex rotation, in the butterflies and in
//   the physics, is three shears. A shear has determinant exactly one whatever
//   its rounded coefficient is, so each rotation preserves phase-space area
//   and the inverse transform is the exact algebraic inverse of the forward
//   one. Rounding then adds only unbiased noise; a (cos, sin) pair that is
//   not exactly on the unit circle would instead drift every step.

struct WLLattice {
    uint rank;
    uint total;
    uint pad0;
    uint pad1;
    uint4 shift;    // bit offset of each axis in the flat index
    uint4 mask;     // extent - 1
    float4 length;  // physical box length per axis
};

struct WLPass {
    uint axisShift;     // bit offset of the transformed axis
    uint log2Length;    // log2 of the axis extent M
    uint log2Fibers;    // log2 of the fibers one threadgroup transforms
    uint twiddleShift;  // log2(twiddle table period / M)
    uint flags;
    float direction;    // +1 forward, -1 inverse (plain passes)
    float scale;        // applied on store
    uint pad;
};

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

// The twiddle table covers half a period of 2^WL_TWIDDLE_LOG2 points.
#define WL_TWIDDLE_LOG2 11u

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

static inline float4 wl_position(uint flat, constant WLLattice& L) {
    float4 x = float4(0.0f);
    for (uint d = 0; d < L.rank; ++d) {
        const uint n = L.mask[d] + 1u;
        const uint c = (flat >> L.shift[d]) & L.mask[d];
        x[d] = (float(c) / float(n) - 0.5f) * L.length[d];
    }
    return x;
}

static inline float wl_r2(uint flat, constant WLLattice& L) {
    const float4 x = wl_position(flat, L);
    return dot(x, x);
}

static inline uint wl_bitrev(uint x, uint bits) {
    return reverse_bits(x) >> (32u - bits);
}

// |k|^2 at a site of a transformed field, whose axes are in bit-reversed order.
static inline float wl_k2_spectral(uint flat, constant WLLattice& L) {
    float k2 = 0.0f;
    for (uint d = 0; d < L.rank; ++d) {
        const uint n = L.mask[d] + 1u;
        const uint c = wl_bitrev((flat >> L.shift[d]) & L.mask[d], popcount(L.mask[d]));
        const float m = (c < (n >> 1)) ? float(c) : float(c) - float(n);
        const float k = m * (2.0f * M_PI_F / L.length[d]);
        k2 += k * k;
    }
    return k2;
}

// Rotation by a small angle as three shears, given t = tan(angle / 2) and
// s = sin(angle), and its exact inverse.
static inline float2 wl_shear_rotate(float2 v, float t, float s) {
    v.x -= t * v.y;
    v.y += s * v.x;
    v.x -= t * v.y;
    return v;
}

static inline float2 wl_shear_unrotate(float2 v, float t, float s) {
    v.x += t * v.y;
    v.y -= s * v.x;
    v.x += t * v.y;
    return v;
}

// Multiplication by i^q, which is exact.
static inline float2 wl_quarter_turns(float2 v, int q) {
    q &= 3;
    return (q == 0) ? v : ((q == 1) ? float2(-v.y, v.x) : ((q == 2) ? -v : float2(v.y, -v.x)));
}

// Rotation by any angle: quarter turns, then shears for the remainder.
static inline float2 wl_rotate(float2 v, float angle) {
    const float q = rint(angle * (2.0f / M_PI_F));
    float c;
    const float s = sincos(fma(-q, M_PI_2_F, angle), c);
    return wl_quarter_turns(wl_shear_rotate(v, s / (1.0f + c), s), int(q));
}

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

// Everything a thread needs to know about its place in a strided fiber.
struct WLFiber {
    uint logM;
    uint halfM;
    uint t;       // butterfly index within the fiber
    uint offset;  // start of this fiber in threadgroup memory
    uint base;    // flat index of the fiber's first element
    uint stride;
    uint fiber;
};

static inline WLFiber wl_fiber(constant WLPass& P, uint tid, uint tgId) {
    WLFiber F;
    F.logM = P.log2Length;
    F.halfM = 1u << (F.logM - 1u);
    const uint f = tid >> (F.logM - 1u);
    F.t = tid & (F.halfM - 1u);
    F.offset = f << F.logM;
    F.fiber = (tgId << P.log2Fibers) | f;
    const uint lowMask = (1u << P.axisShift) - 1u;
    F.base = (F.fiber & lowMask) | ((F.fiber >> P.axisShift) << (P.axisShift + F.logM));
    F.stride = 1u << P.axisShift;
    return F;
}

// The butterfly at `stage` for this thread, and its twiddle exp(-2 pi i j / T)
// as quarter turns plus the shear pair stored in the table.
#define WL_BUTTERFLY(F, P, stage)                                                         \
    const uint halfLen = 1u << (stage);                                                   \
    const uint pos = F.t & (halfLen - 1u);                                                \
    const uint idxA = F.offset + (F.t >> (stage)) * (halfLen << 1) + pos;                 \
    const uint idxB = idxA + halfLen;                                                     \
    const uint j = pos << (P.twiddleShift + F.logM - 1u - (stage));                       \
    const float2 ts = twiddle[j];                                                         \
    const int turns = int((j + (1u << (WL_TWIDDLE_LOG2 - 3u))) >> (WL_TWIDDLE_LOG2 - 2u));

// Forward, decimation in frequency: natural order in, bit-reversed order out.
#define WL_FORWARD_STAGES(F, P)                                                           \
    for (uint down = 0; down < F.logM; ++down) {                                          \
        WL_BUTTERFLY(F, P, F.logM - 1u - down)                                            \
        const float2 a = shared[idxA];                                                    \
        const float2 b = shared[idxB];                                                    \
        shared[idxA] = a + b;                                                             \
        shared[idxB] = wl_quarter_turns(wl_shear_rotate(a - b, ts.x, ts.y), -turns);      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    }

// Inverse, decimation in time: undoes the forward stages in reverse order.
#define WL_INVERSE_STAGES(F, P)                                                           \
    for (uint stage = 0; stage < F.logM; ++stage) {                                       \
        WL_BUTTERFLY(F, P, stage)                                                         \
        const float2 a = shared[idxA];                                                    \
        const float2 b = wl_shear_unrotate(wl_quarter_turns(shared[idxB], turns), ts.x, ts.y); \
        shared[idxA] = a + b;                                                             \
        shared[idxB] = a - b;                                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    }

// ---------------------------------------------------------------------------
// 1. Plain FFT along one axis, forward or inverse. Each threadgroup transforms
//    2^log2Fibers fibers in threadgroup memory, so small axes still fill one.
// ---------------------------------------------------------------------------
kernel void wl_fft_axis(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* auxField [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLPass& P [[buffer(4)]],
    constant float* cLoad [[buffer(5)]],
    constant float* cStore [[buffer(6)]],
    constant float2* twiddle [[buffer(7)]],
    threadgroup float2* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    const WLFiber F = wl_fiber(P, tid, tgId);
    const uint i0 = F.t;
    const uint i1 = F.t + F.halfM;
    const uint g0 = F.base + i0 * F.stride;
    const uint g1 = F.base + i1 * F.stride;

    float2 v0 = src[g0];
    float2 v1 = src[g1];
    if (P.flags & WL_LOAD_NONLINEAR) {
        v0 = wl_apply_nonlinear(v0, g0, WL_AUX(auxField, g0), L, cLoad);
        v1 = wl_apply_nonlinear(v1, g1, WL_AUX(auxField, g1), L, cLoad);
    } else if (P.flags & WL_LOAD_AUX_SOURCE) {
        v0 = float2(wl_aux_source(dot(v0, v0), cLoad), 0.0f);
        v1 = float2(wl_aux_source(dot(v1, v1), cLoad), 0.0f);
    }
    shared[F.offset + i0] = v0;
    shared[F.offset + i1] = v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (P.direction > 0.0f) {
        WL_FORWARD_STAGES(F, P)
    } else {
        WL_INVERSE_STAGES(F, P)
    }

    float2 o0 = shared[F.offset + i0] * P.scale;
    float2 o1 = shared[F.offset + i1] * P.scale;
    if (P.flags & WL_STORE_NONLINEAR) {
        o0 = wl_apply_nonlinear(o0, g0, WL_AUX(auxField, g0), L, cStore);
        o1 = wl_apply_nonlinear(o1, g1, WL_AUX(auxField, g1), L, cStore);
    }
    dst[g0] = o0;
    dst[g1] = o1;
}

// ---------------------------------------------------------------------------
// 2. Fused pass: forward along the axis, k-space operator, inverse. The
//    spectrum never leaves threadgroup memory.
// ---------------------------------------------------------------------------
kernel void wl_fft_fused(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* auxField [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant WLPass& P [[buffer(4)]],
    constant float* cLoad [[buffer(5)]],
    constant float* cStore [[buffer(6)]],
    constant float2* twiddle [[buffer(7)]],
    constant float* cK [[buffer(8)]],
    threadgroup float2* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    const WLFiber F = wl_fiber(P, tid, tgId);
    const uint i0 = F.t;
    const uint i1 = F.t + F.halfM;
    const uint g0 = F.base + i0 * F.stride;
    const uint g1 = F.base + i1 * F.stride;

    float2 v0 = src[g0];
    float2 v1 = src[g1];
    if (P.flags & WL_LOAD_NONLINEAR) {
        v0 = wl_apply_nonlinear(v0, g0, WL_AUX(auxField, g0), L, cLoad);
        v1 = wl_apply_nonlinear(v1, g1, WL_AUX(auxField, g1), L, cLoad);
    } else if (P.flags & WL_LOAD_AUX_SOURCE) {
        v0 = float2(wl_aux_source(dot(v0, v0), cLoad), 0.0f);
        v1 = float2(wl_aux_source(dot(v1, v1), cLoad), 0.0f);
    }
    shared[F.offset + i0] = v0;
    shared[F.offset + i1] = v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WL_FORWARD_STAGES(F, P)

    if (P.flags & WL_KOP_LINEAR) {
        shared[F.offset + i0] = wl_rotate(shared[F.offset + i0], -wl_linear_phase(wl_k2_spectral(g0, L), cK));
        shared[F.offset + i1] = wl_rotate(shared[F.offset + i1], -wl_linear_phase(wl_k2_spectral(g1, L), cK));
    } else if (P.flags & WL_KOP_AUX_FILTER) {
        shared[F.offset + i0] *= wl_aux_filter(wl_k2_spectral(g0, L), cK);
        shared[F.offset + i1] *= wl_aux_filter(wl_k2_spectral(g1, L), cK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WL_INVERSE_STAGES(F, P)

    float2 o0 = shared[F.offset + i0] * P.scale;
    float2 o1 = shared[F.offset + i1] * P.scale;
    if (P.flags & WL_STORE_NONLINEAR) {
        o0 = wl_apply_nonlinear(o0, g0, WL_AUX(auxField, g0), L, cStore);
        o1 = wl_apply_nonlinear(o1, g1, WL_AUX(auxField, g1), L, cStore);
    }
    dst[g0] = o0;
    dst[g1] = o1;
}

// ---------------------------------------------------------------------------
// 3. Standalone nonlinear pass (models with a non-local field, end of frame).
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
// 4. Diagnostics in x: per-256-block (mass, potential energy, max |psi|).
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
// 5. Diagnostics in k: transform the last axis and reduce in place. One row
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

// Sum the per-fiber rows in chunks so the CPU only reads a few hundred values.
kernel void wl_reduce_rows(
    device const float* rows [[buffer(0)]],
    device float* chunks [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],   // rowCount, columns, rowsPerChunk
    uint2 gid [[thread_position_in_grid]]
) {
    const uint first = gid.y * dims.z;
    const uint last = min(dims.x, first + dims.z);
    float sum = 0.0f;
    for (uint r = first; r < last; ++r) sum += rows[r * dims.y + gid.x];
    chunks[gid.y * dims.y + gid.x] = sum;
}

// ---------------------------------------------------------------------------
// 6. Initial conditions on the GPU. A seed is a deterministic field of x, plus
//    an optional isotropic random field built in k-space from the model's
//    power spectrum and transformed back.
// ---------------------------------------------------------------------------
static inline uint wl_pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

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

kernel void wl_sum_squares(
    device const float2* field [[buffer(0)]],
    device float4* partialOut [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float sSum[256];
    float value = 0.0f;
    if (gid < L.total) {
        const float2 v = field[gid];
        value = dot(v, v);
    }
    sSum[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sSum[tid] += sSum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partialOut[tgId] = float4(sSum[0], 0.0f, 0.0f, 0.0f);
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
// 7. Interactive pulse: add a Gaussian bump aligned with the local phase.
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
