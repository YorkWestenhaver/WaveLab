#include <metal_stdlib>
using namespace metal;

// WaveLabApp render shaders: 1D tank with space-time waterfall, 2D lit
// surface, 3D and 4D volume ray march.
//
// Every view can draw in comoving or physical coordinates. `zoom` is 1 / a(t):
// a fixed physical window shows the central 1 / a of the comoving box, so an
// expanding box visibly stretches. `dilution` is a^(-d/2), the factor between
// the simulated comoving field and the physical one.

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

// ---------------------------------------------------------------------------
// 1D: write the newest row of the space-time waterfall. The row is resampled
// into the view's coordinates, so in physical view worldlines fan out.
// ---------------------------------------------------------------------------
struct WaterfallUniforms {
    uint n;
    uint width;
    uint row;
    float zoom;
    float dilution;
};

kernel void write_waterfall_row(
    device const float2* psi [[buffer(0)]],
    texture2d<float, access::write> waterfall [[texture(0)]],
    constant WaterfallUniforms& u [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.width) return;
    const float x = (float(gid) + 0.5f) / float(u.width);
    const float2 v = sample_field_1d(psi, u.n, 0.5f + (x - 0.5f) * u.zoom) * u.dilution;
    waterfall.write(float4(v, 0.0f, 1.0f), uint2(gid, u.row));
}

// ---------------------------------------------------------------------------
// 1D: tank above, waterfall below.
// ---------------------------------------------------------------------------
struct TankUniforms {
    uint n;
    uint waterfallHeight;
    uint waterfallHead;
    uint highlight;      // 0 none, 1 time, 2 kinetic, 3 potential, 4 H, 5 spectrum, 6 trap, 7 gravity
    uint flags;          // 1 phase colour, 2 real part, 4 energy densities, 8 thresholds
    float refAmp;
    float maxY;
    float energyScale;
    float split;
    float zoom;
    float dilution;
    float trapOmega2;    // physical trap strength, 0 when absent
    float boxLength;
    float pad;
    float2 viewport;
};

fragment float4 tank_frag(
    FullscreenOut in [[stage_in]],
    device const float2* psi [[buffer(0)]],
    device const float* gradientDensity [[buffer(1)]],
    device const float* potentialDensity [[buffer(2)]],
    constant TankUniforms& u [[buffer(3)]],
    texture2d<float, access::sample> waterfall [[texture(0)]]
) {
    const float2 uv = in.uv;
    const bool showPhase = (u.flags & 1u) != 0u;
    const bool showReal = (u.flags & 2u) != 0u;
    const bool showEnergy = (u.flags & 4u) != 0u || u.highlight == 2u || u.highlight == 3u || u.highlight == 7u;
    const bool showThresholds = (u.flags & 8u) != 0u;

    if (abs(uv.y - u.split) * u.viewport.y < 1.25f) {
        return float4(0.18, 0.36, 0.56, 1.0);
    }

    if (uv.y > u.split) {
        // Newest row at the top, older rows below.
        const float age = (uv.y - u.split) / (1.0f - u.split);
        constexpr sampler s(coord::normalized, address::repeat, filter::linear);
        const float head = (float(u.waterfallHead) + 0.5f) / float(u.waterfallHeight);
        const float2 v = waterfall.sample(s, float2(uv.x, fract(head - age * 0.992f))).xy;
        const float amp = length(v);
        float3 col = amplitude_colormap(amp / max(u.refAmp * 3.1f, 0.6f));
        if (showPhase) {
            col = mix(col, col * (0.65f + 0.55f * phase_palette(atan2(v.y, v.x))), 0.35f);
        }
        const float ratio = amp / max(u.refAmp, 0.1f);
        col += float3(0.95, 0.55, 0.25) * smoothstep(0.08f, 0.0f, abs(ratio - 2.0f)) * 0.18f;
        col += float3(1.0, 0.96, 0.85) * smoothstep(0.10f, 0.0f, abs(ratio - 3.0f)) * 0.32f;
        col *= 0.82f + 0.18f * smoothstep(0.0f, 0.04f, age);
        return float4(col, 1.0);
    }

    const float tankHeight = u.split * u.viewport.y;
    const float localY = uv.y / u.split;
    const float baseLine = 0.78f;
    const float span = baseLine - 0.08f;
    const float y = (baseLine - localY) * (u.maxY / span);
    const float pixel = u.maxY / (span * tankHeight);

    float3 col = mix(float3(0.022, 0.045, 0.092), float3(0.036, 0.075, 0.145), localY);

    if (u.trapOmega2 > 1e-4f) {
        const float x = (uv.x - 0.5f) * u.boxLength;
        const float bowl = 0.125f * u.trapOmega2 * x * x;
        const float boost = (u.highlight == 6u) ? 1.8f : 0.7f;
        const float d = abs(y - bowl) / pixel;
        col += float3(0.55, 0.38, 0.95) * exp(-d * d * 0.18f) * 0.25f * boost;
        if (y > bowl) col += float3(0.18, 0.10, 0.35) * 0.08f * boost;
    }

    col = mix(col, float3(0.24, 0.36, 0.52), smoothstep(1.3f, 0.0f, abs(y) / pixel) * 0.55f);
    const float gridX = abs(fract(uv.x * 8.0f + 0.5f) - 0.5f) * (u.viewport.x / 8.0f);
    col += float3(0.06, 0.11, 0.19) * smoothstep(1.0f, 0.0f, gridX) * 0.4f;

    if (showThresholds && u.refAmp > 0.05f) {
        const float dash = step(0.45f, fract(uv.x * 48.0f));
        col = mix(col, float3(0.32, 0.56, 0.78), smoothstep(1.1f, 0.0f, abs(y - u.refAmp) / pixel) * 0.42f * dash);
        col = mix(col, float3(0.95, 0.52, 0.26), smoothstep(1.2f, 0.0f, abs(y - 2.0f * u.refAmp) / pixel) * 0.55f * dash);
        col = mix(col, float3(1.00, 0.84, 0.36), smoothstep(1.2f, 0.0f, abs(y - 3.0f * u.refAmp) / pixel) * 0.50f * dash);
    }

    // The field at this pixel and one pixel to either side, for a stroke of
    // constant width whatever the slope.
    const float du = u.zoom / max(u.viewport.x, 1.0f);
    const float centre = 0.5f + (uv.x - 0.5f) * u.zoom;
    const float2 vC = sample_field_1d(psi, u.n, centre) * u.dilution;
    const float2 vL = sample_field_1d(psi, u.n, centre - du) * u.dilution;
    const float2 vR = sample_field_1d(psi, u.n, centre + du) * u.dilution;
    const float amp = length(vC);
    const float3 phaseColor = showPhase ? phase_palette(atan2(vC.y, vC.x)) : float3(0.18, 0.78, 0.96);

    if (showEnergy) {
        const float scale = u.energyScale * u.dilution * u.dilution;
        const float kinC = sample_scalar_1d(gradientDensity, u.n, centre) * scale;
        const float kinL = sample_scalar_1d(gradientDensity, u.n, centre - du) * scale;
        const float kinR = sample_scalar_1d(gradientDensity, u.n, centre + du) * scale;
        const float potC = sample_scalar_1d(potentialDensity, u.n, centre) * scale;
        const float potL = sample_scalar_1d(potentialDensity, u.n, centre - du) * scale;
        const float potR = sample_scalar_1d(potentialDensity, u.n, centre + du) * scale;
        const float kinBoost = (u.highlight == 2u) ? 1.55f : 0.85f;
        const float potBoost = (u.highlight == 3u || u.highlight == 7u) ? 1.55f : 0.85f;

        if (y >= 0.0f && y <= kinC) {
            col = mix(col, float3(0.08, 0.78, 0.98), (0.14f + 0.18f * clamp(y / max(kinC, 0.01f), 0.0f, 1.0f)) * kinBoost);
        }
        const float dKin = abs(y - kinC) / max(length(float2(pixel, 0.5f * (kinR - kinL))), 1e-5f);
        col += float3(0.22, 0.90, 1.00) * smoothstep(2.1f, 0.0f, dKin) * 0.72f * kinBoost;

        const bool inside = (potC < 0.0f) ? (y <= 0.0f && y >= potC) : (y >= 0.0f && y <= potC);
        if (inside) {
            col = mix(col, float3(1.00, 0.42, 0.30), (0.16f + 0.22f * clamp(abs(y) / max(abs(potC), 0.01f), 0.0f, 1.0f)) * potBoost);
        }
        const float dPot = abs(y - potC) / max(length(float2(pixel, 0.5f * (potR - potL))), 1e-5f);
        col += float3(1.00, 0.52, 0.34) * smoothstep(2.2f, 0.0f, dPot) * 0.78f * potBoost;
    }

    if (y >= 0.0f && y <= amp) {
        const float depth = clamp(y / max(amp, 0.01f), 0.0f, 1.0f);
        const float hot = smoothstep(1.75f * u.refAmp, 3.0f * u.refAmp, amp);
        col = mix(col, mix(phaseColor * 0.55f, float3(1.0, 0.78, 0.36), hot * 0.65f), 0.14f + 0.34f * pow(depth, 1.8f));
    }

    if (showReal) {
        const float d = abs(y - vC.x) / max(length(float2(pixel, 0.5f * (vR.x - vL.x))), 1e-5f);
        const float boost = (u.highlight == 1u) ? 1.5f : 1.0f;
        col = mix(col, float3(0.76, 0.72, 1.00), clamp(smoothstep(1.85f, 0.0f, d) * 0.62f * boost, 0.0f, 0.95f));
    }

    const float dAmp = abs(y - amp) / max(length(float2(pixel, 0.5f * (length(vR) - length(vL)))), 1e-5f);
    const float heat = smoothstep(1.8f * u.refAmp, 2.95f * u.refAmp, amp);
    const float3 crest = mix(mix(float3(0.55, 0.94, 1.00), phaseColor * 1.15f, showPhase ? 0.55f : 0.0f), float3(1.00, 0.90, 0.52), heat);
    col += crest * exp(-dAmp * 0.22f) * (0.45f + 0.38f * heat);
    col = mix(col, mix(crest, float3(1.0, 0.99, 0.96), 0.55f + 0.40f * heat), smoothstep(2.25f, 0.45f, dAmp));

    return float4(clamp(col, 0.0f, 1.0f), 1.0);
}

// ---------------------------------------------------------------------------
// 2D: lit height field. The mesh is at most 512 on a side and samples the
// field, so a finer lattice costs no more to draw.
// ---------------------------------------------------------------------------
struct SurfaceUniforms {
    float4x4 mvp;
    float3 cameraPos;
    uint nx;
    uint ny;
    uint mesh;
    uint flags;
    float refAmp;
    float heightScale;
    float zoom;
    float dilution;
};

struct SurfaceOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float amp;
    float phase;
    float2 gridUV;
};

inline float2 sample_field_2d(device const float2* psi, uint nx, uint ny, float2 uv) {
    const float2 f = fract(uv) * float2(nx, ny);
    const uint x0 = uint(f.x) % nx;
    const uint y0 = uint(f.y) % ny;
    const uint x1 = (x0 + 1u) % nx;
    const uint y1 = (y0 + 1u) % ny;
    const float2 t = fract(f);
    return mix(mix(psi[y0 * nx + x0], psi[y0 * nx + x1], t.x), mix(psi[y1 * nx + x0], psi[y1 * nx + x1], t.x), t.y);
}

vertex SurfaceOut surface_vert(
    uint vid [[vertex_id]],
    device const float2* psi [[buffer(0)]],
    constant SurfaceUniforms& u [[buffer(1)]]
) {
    const float2 grid = float2(vid % u.mesh, vid / u.mesh) / float(u.mesh - 1u);
    const float2 uv = 0.5f + (grid - 0.5f) * u.zoom;
    const float cell = u.zoom / float(u.mesh);
    const float extent = 4.4f;

    const float2 v = sample_field_2d(psi, u.nx, u.ny, uv) * u.dilution;
    const float amp = length(v);
    const float scale = u.heightScale * u.dilution;
    const float hL = length(sample_field_2d(psi, u.nx, u.ny, uv - float2(cell, 0.0f))) * scale;
    const float hR = length(sample_field_2d(psi, u.nx, u.ny, uv + float2(cell, 0.0f))) * scale;
    const float hD = length(sample_field_2d(psi, u.nx, u.ny, uv - float2(0.0f, cell))) * scale;
    const float hU = length(sample_field_2d(psi, u.nx, u.ny, uv + float2(0.0f, cell))) * scale;
    const float spacing = extent / float(u.mesh);

    SurfaceOut out;
    out.worldPos = float3((grid.x - 0.5f) * extent, (amp - u.refAmp * 0.65f) * u.heightScale, (grid.y - 0.5f) * extent);
    out.position = u.mvp * float4(out.worldPos, 1.0);
    out.normal = normalize(float3(-(hR - hL) / (2.0f * spacing), 1.0f, -(hU - hD) / (2.0f * spacing)));
    out.amp = amp;
    out.phase = atan2(v.y, v.x);
    out.gridUV = grid;
    return out;
}

fragment float4 surface_frag(SurfaceOut in [[stage_in]], constant SurfaceUniforms& u [[buffer(1)]]) {
    const float3 N = normalize(in.normal);
    const float3 V = normalize(u.cameraPos - in.worldPos);
    const float3 L1 = normalize(float3(0.55, 0.85, 0.45));
    const float3 L2 = normalize(float3(-0.65, 0.40, -0.55));

    float3 base = amplitude_colormap(in.amp / max(u.refAmp * 3.0f, 0.6f));
    if ((u.flags & 1u) != 0u) {
        base = mix(base, base * (0.55f + 0.70f * phase_palette(in.phase)), 0.45f);
    }
    float3 col = base * (0.34f + 0.72f * max(dot(N, L1), 0.0f) + 0.28f * max(dot(N, L2), 0.0f));
    col += float3(0.70, 0.92, 1.00) * pow(max(dot(N, normalize(L1 + V)), 0.0f), 42.0f) * 0.55f;
    col += float3(0.18, 0.68, 0.96) * pow(1.0f - max(dot(N, V), 0.0f), 3.2f) * 0.42f;

    const float2 g = abs(fract(in.gridUV * 16.0f - 0.5f) - 0.5f) / max(fwidth(in.gridUV * 16.0f), float2(1e-4));
    col = mix(col, float3(0.45, 0.82, 1.00), (1.0f - clamp(min(g.x, g.y), 0.0f, 1.0f)) * 0.14f);
    col += float3(1.0, 0.86, 0.45) * smoothstep(1.9f * u.refAmp, 3.0f * u.refAmp, in.amp) * 0.45f;
    return float4(clamp(col, 0.0f, 1.0f), 1.0);
}

// ---------------------------------------------------------------------------
// 3D and 4D: copy the field (or a slice along w) into a volume texture, then
// ray march it. The texture holds (re, im), so interpolation is done on the
// complex field and never across a phase wrap.
// ---------------------------------------------------------------------------
struct PackUniforms {
    uint nx;
    uint ny;
    uint nz;
    uint nw;
    float wSlice;   // [0, 1) position along the fourth axis
};

kernel void pack_volume(
    device const float2* psi [[buffer(0)]],
    texture3d<float, access::write> volume [[texture(0)]],
    constant PackUniforms& u [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.nx || gid.y >= u.ny || gid.z >= u.nz) return;
    const uint site = (gid.z * u.ny + gid.y) * u.nx + gid.x;
    float2 v;
    if (u.nw <= 1u) {
        v = psi[site];
    } else {
        const uint slab = u.nx * u.ny * u.nz;
        const float w = fract(u.wSlice) * float(u.nw);
        const uint w0 = uint(w) % u.nw;
        v = mix(psi[w0 * slab + site], psi[((w0 + 1u) % u.nw) * slab + site], fract(w));
    }
    volume.write(float4(v, 0.0f, 1.0f), gid);
}

struct VolumeUniforms {
    float4x4 invViewProj;
    float3 cameraPos;
    uint flags;
    float refAmp;
    float gain;
    float zoom;
    uint steps;
    float2 viewport;
};

inline float2 intersect_box(float3 origin, float3 dir, float3 lo, float3 hi) {
    const float3 inv = 1.0f / dir;
    const float3 t0 = (lo - origin) * inv;
    const float3 t1 = (hi - origin) * inv;
    const float3 tMin = min(t0, t1);
    const float3 tMax = max(t0, t1);
    return float2(max(max(tMin.x, tMin.y), tMin.z), min(min(tMax.x, tMax.y), tMax.z));
}

inline float box_edge_glow(float3 p) {
    const float3 a = abs(p);
    const float dXY = max(abs(a.x - 1.0f), abs(a.y - 1.0f));
    const float dYZ = max(abs(a.y - 1.0f), abs(a.z - 1.0f));
    const float dXZ = max(abs(a.x - 1.0f), abs(a.z - 1.0f));
    return smoothstep(0.018f, 0.0f, min(min(dXY, dYZ), dXZ));
}

fragment float4 volume_frag(
    FullscreenOut in [[stage_in]],
    constant VolumeUniforms& u [[buffer(0)]],
    texture3d<float, access::sample> volume [[texture(0)]]
) {
    const float2 ndc = float2(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f);
    const float4 pNear = u.invViewProj * float4(ndc, 0.0, 1.0);
    const float4 pFar = u.invViewProj * float4(ndc, 1.0, 1.0);
    const float3 origin = u.cameraPos;
    const float3 dir = normalize(pFar.xyz / pFar.w - pNear.xyz / pNear.w);

    const float radius = length(ndc * float2(u.viewport.x / max(u.viewport.y, 1.0f), 1.0f));
    const float3 background = mix(float3(0.032, 0.068, 0.135), float3(0.015, 0.028, 0.060), clamp(radius * 0.72f, 0.0f, 1.0f));

    const float2 hit = intersect_box(origin, dir, float3(-1.0f), float3(1.0f));
    if (hit.x > hit.y || hit.y < 0.0f) return float4(background, 1.0);

    const float tStart = max(hit.x, 0.0f);
    const float dt = (hit.y - tStart) / float(u.steps);
    // Offset each ray by a per-pixel fraction of a step so the fixed step
    // count shows as fine grain instead of bands.
    const float jitter = fract(52.9829189f * fract(dot(in.position.xy, float2(0.06711056f, 0.00583715f))));

    constexpr sampler s(coord::normalized, address::repeat, filter::linear);
    const bool showPhase = (u.flags & 1u) != 0u;
    float3 colour = float3(0.0);
    float alpha = 0.0;

    for (uint i = 0; i < u.steps; ++i) {
        const float3 p = origin + dir * (tStart + (float(i) + jitter) * dt);
        const float2 v = volume.sample(s, 0.5f + 0.5f * p * u.zoom).xy;
        const float rel = length(v) / max(u.refAmp, 0.15f);

        // Over-densities stand out; a faint haze keeps the background legible.
        const float density = smoothstep(0.82f, 2.75f, rel) * u.gain + smoothstep(0.18f, 1.15f, rel) * 0.045f;
        if (density > 0.001f) {
            float3 tint = amplitude_colormap(clamp((rel - 0.35f) / 2.65f, 0.0f, 1.0f));
            if (showPhase) {
                tint = mix(tint, tint * (0.55f + 0.70f * phase_palette(atan2(v.y, v.x))), 0.45f);
            }
            const float a = 1.0f - exp(-density * dt * 2.4f);
            colour += (1.0f - alpha) * tint * a * 1.45f;
            alpha += (1.0f - alpha) * a;
            if (alpha > 0.97f) break;
        }
    }

    float3 result = background * (1.0f - alpha) + colour;
    result += float3(0.26, 0.54, 0.84) * (box_edge_glow(origin + dir * tStart) * 0.45f + box_edge_glow(origin + dir * hit.y) * 0.18f);
    return float4(clamp(result, 0.0f, 1.0f), 1.0);
}
