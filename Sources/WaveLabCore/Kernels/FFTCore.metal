#include <metal_stdlib>
using namespace metal;

// WaveLabCore FFT core: the lattice, the transform and the reductions every
// spectral solver shares.
//
// This file is the first half of a compiled library. A client's source is
// appended to it and the two are compiled together, so what the client does
// on the way into and out of a transform is inlined into the FFT kernels and
// costs no extra memory pass. A client defines the three hooks declared
// below; the wave models and each spectral water method are clients.
//
// Layout conventions
//   A field is a flat array of complex values. Every axis extent is a power
//   of two, so the coordinate along axis d is (flat >> shift[d]) & mask[d].
//   Wavenumbers and positions are computed from the index; no k or r tables.
//
// A round trip through k-space on a rank-r lattice costs 2r - 1 passes over
// memory: r - 1 forward axes, one fused pass that transforms the last axis,
// applies the k-space hook and transforms back, and r - 1 inverse axes. The
// load hook rides on the first pass and the store hook on the last.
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
    uint flags;         // passed to the client hooks
    float direction;    // +1 forward, -1 inverse (plain passes)
    float scale;        // applied on store
    uint pad;
};

// The twiddle table covers half a period of 2^WL_TWIDDLE_LOG2 points.
#define WL_TWIDDLE_LOG2 11u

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

// Signed wavevector at a site of a transformed field (bit-reversed axes).
static inline float4 wl_kvec_spectral(uint flat, constant WLLattice& L) {
    float4 k = float4(0.0f);
    for (uint d = 0; d < L.rank; ++d) {
        const uint n = L.mask[d] + 1u;
        const uint c = wl_bitrev((flat >> L.shift[d]) & L.mask[d], popcount(L.mask[d]));
        const float m = (c < (n >> 1)) ? float(c) : float(c) - float(n);
        k[d] = m * (2.0f * M_PI_F / L.length[d]);
    }
    return k;
}

// Flat index, in a transformed field, of the site holding wavevector -k.
static inline uint wl_mirror_spectral(uint flat, constant WLLattice& L) {
    uint out = 0u;
    for (uint d = 0; d < L.rank; ++d) {
        const uint bits = popcount(L.mask[d]);
        const uint c = wl_bitrev((flat >> L.shift[d]) & L.mask[d], bits);
        out |= wl_bitrev((0u - c) & L.mask[d], bits) << L.shift[d];
    }
    return out;
}

static inline uint wl_pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// ---------------------------------------------------------------------------
// Client hooks. `flags` is WLPass.flags and `c` the coefficients bound for
// that hook; `aux` is whatever the client bound as its second field.
//   wl_on_load    applied to each value read by the first pass of a transform
//   wl_on_kspace  applied in k-space by the fused pass
//   wl_on_store   applied to each value written by the last pass
// ---------------------------------------------------------------------------
static inline float2 wl_on_load(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c);
static inline float2 wl_on_kspace(float2 v, uint flat, constant WLLattice& L, uint flags, constant float* c);
static inline float2 wl_on_store(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c);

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
// 1. FFT along one axis, forward or inverse. Each threadgroup transforms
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

    shared[F.offset + i0] = wl_on_load(src[g0], g0, auxField, L, P.flags, cLoad);
    shared[F.offset + i1] = wl_on_load(src[g1], g1, auxField, L, P.flags, cLoad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (P.direction > 0.0f) {
        WL_FORWARD_STAGES(F, P)
    } else {
        WL_INVERSE_STAGES(F, P)
    }

    dst[g0] = wl_on_store(shared[F.offset + i0] * P.scale, g0, auxField, L, P.flags, cStore);
    dst[g1] = wl_on_store(shared[F.offset + i1] * P.scale, g1, auxField, L, P.flags, cStore);
}

// ---------------------------------------------------------------------------
// 2. Fused pass: forward along the axis, k-space hook, inverse. The spectrum
//    never leaves threadgroup memory.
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

    shared[F.offset + i0] = wl_on_load(src[g0], g0, auxField, L, P.flags, cLoad);
    shared[F.offset + i1] = wl_on_load(src[g1], g1, auxField, L, P.flags, cLoad);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WL_FORWARD_STAGES(F, P)

    shared[F.offset + i0] = wl_on_kspace(shared[F.offset + i0], g0, L, P.flags, cK);
    shared[F.offset + i1] = wl_on_kspace(shared[F.offset + i1], g1, L, P.flags, cK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WL_INVERSE_STAGES(F, P)

    dst[g0] = wl_on_store(shared[F.offset + i0] * P.scale, g0, auxField, L, P.flags, cStore);
    dst[g1] = wl_on_store(shared[F.offset + i1] * P.scale, g1, auxField, L, P.flags, cStore);
}

// ---------------------------------------------------------------------------
// 3. Reductions.
// ---------------------------------------------------------------------------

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

// Sum of |f|^2 per 256-site block.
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
