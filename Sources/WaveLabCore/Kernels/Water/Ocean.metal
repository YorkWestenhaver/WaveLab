// The FFT ocean as a client of the FFT core.
//
// The state is the complex amplitude A(k) of every wave on the lattice, kept
// in k-space in the transform's bit-reversed layout. The surface is
//
//     zeta(x, t) = sum over k of A(k) exp(i k.x),    eta = Re zeta,
//
// and linear theory turns each amplitude at its own frequency, so a step of
// any length is one exact phase rotation per site and no transform. Drawing
// costs two inverse transforms: one for zeta, one for the horizontal
// displacement of the surface, whose two real components ride in one complex
// field.

// The ocean does its k-space work in its own kernels, so the hooks pass through.
static inline float2 wl_on_load(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) { return v; }
static inline float2 wl_on_kspace(float2 v, uint flat, constant WLLattice& L, uint flags, constant float* c) { return v; }
static inline float2 wl_on_store(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) { return v; }

#define OCEAN_BINS 48u
#define OCEAN_COLUMNS (OCEAN_BINS + 1u)

// Matches OceanUniforms in LinearOceanSolver.swift.
struct OceanParams {
    float gravity;
    float depth;
    float chop;         // scale of the horizontal displacement
    float phaseTime;    // seconds to advance by
    float2 windDirection;
    float windSpeed;
    float spread;       // exponent s of cos^2s((theta - theta_wind) / 2)
    float gamma;        // peak enhancement, 1 for Pierson-Moskowitz
    float spreadNorm;   // makes the spreading function integrate to one
    uint seed;
    float invBinWidth;
    float4 packet;      // centre x, centre y, width, height
    float2 carrier;     // wavevector the packet rides on, zero for a bump at rest
    float2 pad;
};

static inline float ocean_omega(float k, constant OceanParams& P) {
    return sqrt(P.gravity * k * tanh(min(k * P.depth, 20.0f)));
}

// Root of the expected |A(k)|^2 / 2 of a wind sea: a JONSWAP frequency
// spectrum with cos^2s spreading, written per lattice mode.
static inline float ocean_wind_envelope(float2 k, constant WLLattice& L, constant OceanParams& P) {
    const float kk = length(k);
    const float omega = sqrt(P.gravity * kk);
    const float peak = 0.855f * P.gravity / P.windSpeed;
    const float sigma = (omega <= peak) ? 0.07f : 0.09f;
    const float offset = (omega - peak) / (sigma * peak);
    const float ratio = peak / omega;
    const float frequencySpectrum = 0.0081f * P.gravity * P.gravity / (omega * omega * omega * omega * omega)
        * exp(-1.25f * ratio * ratio * ratio * ratio) * pow(P.gamma, exp(-0.5f * offset * offset));
    const float cosHalf = sqrt(max(0.0f, 0.5f * (1.0f + dot(k, P.windDirection) / kk)));
    const float spreading = P.spreadNorm * pow(cosHalf, 2.0f * P.spread);
    // S(omega) d omega = S_k dk, spread over direction and divided by k for the area element.
    const float density = frequencySpectrum * (P.gravity / (2.0f * omega)) * spreading / kk;
    const float2 dk = 2.0f * M_PI_F / L.length.xy;
    return sqrt(density * dk.x * dk.y);
}

// Amplitude at k of a Gaussian packet of the given height and width centred
// on packet.xy. With a zero carrier it is a bump released from rest.
static inline float2 ocean_packet(float2 k, constant WLLattice& L, constant OceanParams& P) {
    const float width = P.packet.z;
    const float2 offset = k - P.carrier;
    const float size = P.packet.w * (2.0f * M_PI_F * width * width / (L.length.x * L.length.y)) * exp(-0.5f * dot(offset, offset) * width * width);
    // Site n sits at x = (n / N - 1/2) L, so the transform's origin is the box corner.
    const float phase = -dot(k, P.packet.xy + 0.5f * L.length.xy);
    float c;
    const float s = sincos(phase, c);
    return size * float2(c, s);
}

// ---------------------------------------------------------------------------
// 1. Initial amplitudes: a random wind sea.
// ---------------------------------------------------------------------------
kernel void ocean_seed_wind(
    device float2* amplitude [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant OceanParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 k = wl_kvec_spectral(gid, L).xy;
    float2 a = float2(0.0f);
    if (dot(k, k) > 0.0f) {
        const uint h1 = wl_pcg(gid ^ (P.seed * 0x9E3779B9u));
        const uint h2 = wl_pcg(h1 + 0x85EBCA6Bu);
        const float u1 = (float(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float u2 = float(h2 >> 8) * (1.0f / 16777216.0f);
        const float radius = ocean_wind_envelope(k, L, P) * sqrt(-2.0f * log(u1));
        float c;
        const float s = sincos(2.0f * M_PI_F * u2, c);
        a = radius * float2(c, s);
    }
    amplitude[gid] = a;
}

// ---------------------------------------------------------------------------
// 2. Add a packet, to still water or to a running sea.
// ---------------------------------------------------------------------------
kernel void ocean_add_packet(
    device float2* amplitude [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant OceanParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    amplitude[gid] += ocean_packet(wl_kvec_spectral(gid, L).xy, L, P);
}

// ---------------------------------------------------------------------------
// 3. Advance: every amplitude turns by omega(k) t. Exact for any t.
// ---------------------------------------------------------------------------
kernel void ocean_advance(
    device float2* amplitude [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant OceanParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float k = length(wl_kvec_spectral(gid, L).xy);
    amplitude[gid] = wl_rotate(amplitude[gid], -ocean_omega(k, P) * P.phaseTime);
}

// ---------------------------------------------------------------------------
// 4. Spectrum of the horizontal displacement. A particle at the surface moves
//    in a circle, so its sideways shift is D = F^-1(i k/|k| eta_k), with eta_k
//    the spectrum of the real height. D is real, and Dx + i Dy is written as
//    one complex spectrum.
// ---------------------------------------------------------------------------
kernel void ocean_displacement_spectrum(
    device const float2* amplitude [[buffer(0)]],
    device float2* displacement [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 k = wl_kvec_spectral(gid, L).xy;
    const float kk = length(k);
    float2 g = float2(0.0f);
    if (kk > 0.0f) {
        const float2 a = amplitude[gid];
        const float2 b = amplitude[wl_mirror_spectral(gid, L)];
        const float2 eta = 0.5f * (a + float2(b.x, -b.y));
        const float2 n = k / kk;
        g = n.x * float2(-eta.y, eta.x) - n.y * eta;
    }
    displacement[gid] = g;
}

// ---------------------------------------------------------------------------
// 5. The picture and the x-space sums. Each site becomes (height, shift x,
//    shift y, foam); foam appears where the shifted surface folds over, which
//    is where the Jacobian of the shift falls towards zero. Per 256-site
//    block: (sum of height squared, highest crest, deepest trough, foam).
// ---------------------------------------------------------------------------
kernel void ocean_pack(
    device const float2* zeta [[buffer(0)]],
    device const float2* displacement [[buffer(1)]],
    device float4* surface [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant OceanParams& P [[buffer(4)]],
    device float4* partialOut [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float sSquare[256];
    threadgroup float sCrest[256];
    threadgroup float sTrough[256];
    threadgroup float sFoam[256];

    float eta = 0.0f;
    float foam = 0.0f;
    if (gid < L.total) {
        const uint x = gid & L.mask[0];
        const uint y = (gid >> L.shift[1]) & L.mask[1];
        const float2 east = displacement[(y << L.shift[1]) | ((x + 1u) & L.mask[0])];
        const float2 west = displacement[(y << L.shift[1]) | ((x - 1u) & L.mask[0])];
        const float2 north = displacement[(((y + 1u) & L.mask[1]) << L.shift[1]) | x];
        const float2 south = displacement[(((y - 1u) & L.mask[1]) << L.shift[1]) | x];
        const float2 spacing = L.length.xy / float2(L.mask[0] + 1u, L.mask[1] + 1u);
        const float2 ddx = P.chop * (east - west) / (2.0f * spacing.x);
        const float2 ddy = P.chop * (north - south) / (2.0f * spacing.y);
        const float jacobian = (1.0f + ddx.x) * (1.0f + ddy.y) - ddx.y * ddy.x;
        eta = zeta[gid].x;
        foam = saturate((0.72f - jacobian) * 3.0f);
        surface[gid] = float4(eta, P.chop * displacement[gid], foam);
    }
    sSquare[tid] = eta * eta;
    sCrest[tid] = eta;
    sTrough[tid] = -eta;
    sFoam[tid] = foam;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sSquare[tid] += sSquare[tid + stride];
            sCrest[tid] = max(sCrest[tid], sCrest[tid + stride]);
            sTrough[tid] = max(sTrough[tid], sTrough[tid + stride]);
            sFoam[tid] += sFoam[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        partialOut[tgId] = float4(sSquare[0], sCrest[0], sTrough[0], sFoam[0]);
    }
}

// ---------------------------------------------------------------------------
// 6. The k-space sums, one row of the lattice per thread: total |A|^2, then
//    |A|^2 in equal-width shells of |k|. `wl_reduce_rows` sums the rows.
// ---------------------------------------------------------------------------
kernel void ocean_spectrum_rows(
    device const float2* amplitude [[buffer(0)]],
    device float* rows [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant OceanParams& P [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row > L.mask[1]) return;
    float total = 0.0f;
    float histogram[OCEAN_BINS];
    for (uint b = 0; b < OCEAN_BINS; ++b) histogram[b] = 0.0f;
    for (uint x = 0; x <= L.mask[0]; ++x) {
        const uint site = (row << L.shift[1]) | x;
        const float2 a = amplitude[site];
        const float power = dot(a, a);
        total += power;
        const uint bin = uint(length(wl_kvec_spectral(site, L).xy) * P.invBinWidth);
        if (bin < OCEAN_BINS) histogram[bin] += power;
    }
    const uint base = row * OCEAN_COLUMNS;
    rows[base] = total;
    for (uint b = 0; b < OCEAN_BINS; ++b) rows[base + 1u + b] = histogram[b];
}
