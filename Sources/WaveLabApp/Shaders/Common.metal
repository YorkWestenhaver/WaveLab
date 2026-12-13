#include <metal_stdlib>
using namespace metal;

// What every view's shaders share: the fullscreen triangle, the palettes and
// the periodic samplers. A view's own file is appended to this one and the
// two are compiled together.

struct FullscreenOut {
    float4 position [[position]];
    float2 uv;
};

vertex FullscreenOut fullscreen_vert(uint vid [[vertex_id]]) {
    const float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    FullscreenOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
    return out;
}

// Cyclic palette for the complex phase.
inline float3 phase_palette(float angle) {
    const float t = angle * (0.5f / M_PI_F) + 0.5f;
    const float3 a = float3(0.46, 0.54, 0.62);
    const float3 b = float3(0.42, 0.36, 0.36);
    const float3 d = float3(0.62, 0.14, 0.88);
    return clamp(a + b * cos(2.0f * M_PI_F * (t + d)), 0.0f, 1.0f);
}

// Sequential map for amplitude: deep blue through cyan to gold and white.
inline float3 amplitude_colormap(float x) {
    const float t = clamp(x, 0.0f, 1.0f);
    const float3 c0 = float3(0.020, 0.040, 0.086);
    const float3 c1 = float3(0.035, 0.145, 0.310);
    const float3 c2 = float3(0.055, 0.520, 0.720);
    const float3 c3 = float3(0.320, 0.860, 0.940);
    const float3 c4 = float3(0.990, 0.760, 0.340);
    const float3 c5 = float3(1.000, 0.975, 0.910);
    if (t < 0.22f) return mix(c0, c1, t / 0.22f);
    if (t < 0.48f) return mix(c1, c2, (t - 0.22f) / 0.26f);
    if (t < 0.72f) return mix(c2, c3, (t - 0.48f) / 0.24f);
    if (t < 0.88f) return mix(c3, c4, (t - 0.72f) / 0.16f);
    return mix(c4, c5, (t - 0.88f) / 0.12f);
}

// Periodic linear sampling of the 1D field at u in box units.
inline float2 sample_field_1d(device const float2* psi, uint n, float u) {
    const float fx = fract(u) * float(n);
    const uint i0 = uint(fx) % n;
    return mix(psi[i0], psi[(i0 + 1u) % n], fract(fx));
}

inline float sample_scalar_1d(device const float* values, uint n, float u) {
    const float fx = fract(u) * float(n);
    const uint i0 = uint(fx) % n;
    return mix(values[i0], values[(i0 + 1u) % n], fract(fx));
}
