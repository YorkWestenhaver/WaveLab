// What every method whose state is a spectrum of wave amplitudes shares: the
// parameters of a sea, the dispersion relation and the starting states of the
// sea scenarios. Appended to FFTCore.metal ahead of the method's own kernel
// file, so the FFT ocean and the high-order spectral method start from the
// same amplitudes.
//
// The state is the complex amplitude A(k) of every wave on the lattice, kept
// in k-space in the transform's bit-reversed layout:
//
//     zeta(x) = sum over k of A(k) exp(i k.x),    eta = Re zeta.

// Shells of |k| in the measured spectrum.
#define OCEAN_BINS 48u

// Matches OceanUniforms in OceanSeeding.swift.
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

// omega(k) of a small wave on water of the given depth.
static inline float ocean_frequency(float k, float gravity, float depth) {
    return sqrt(gravity * k * tanh(min(k * depth, 20.0f)));
}

static inline float ocean_omega(float k, constant OceanParams& P) {
    return ocean_frequency(k, P.gravity, P.depth);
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
