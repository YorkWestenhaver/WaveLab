// The particle slice view: a vertical cut through a tank, the particles
// drawn as one body of water. Appended to Common.metal.
//
// Three passes. The first adds a smooth kernel per particle into a field
// texture that covers the tank: (density, density × velocity x, density ×
// velocity y, density × the particle's own density), with density one inside
// still water. The second sums the field down each column of texels: how
// much water lies over every point. The third cuts the field off below half
// density to find the body, lights it from above through the water over it,
// shades its edge with the field's gradient as a surface normal, and draws
// the thin water left over as spray.

struct ParticleSliceUniforms {
    float4 tank;        // xy: the tank's size in metres; zw: one texel of the field, in its uv
    float4 pane;        // xy: the tank's centre in the pane's uv; zw: pane uv per metre
    float4 splat;       // x: kernel radius, metres; y: kernel weight; z: a speed that counts as fast; w: metres per pixel of the pane
    uint4 flags;        // x: 1 colours the water by speed
};

struct SplatOut {
    float4 position [[position]];
    float2 local;       // across the kernel, -1...1
    float3 carried;     // velocity x and y, density over rest density
};

vertex SplatOut particle_splat_vert(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const float4* position [[buffer(0)]],
    device const float4* velocity [[buffer(1)]],
    device const float* density [[buffer(2)]],
    constant ParticleSliceUniforms& u [[buffer(3)]]
) {
    const float2 corner = float2(vid & 1u, vid >> 1) * 2.0f - 1.0f;
    SplatOut out;
    out.position = float4((position[iid].xy + corner * u.splat.x) * 2.0f / u.tank.xy, 0.0f, 1.0f);
    out.local = corner;
    out.carried = float3(velocity[iid].xy, density[iid]);
    return out;
}

fragment float4 particle_splat_frag(SplatOut in [[stage_in]], constant ParticleSliceUniforms& u [[buffer(3)]]) {
    const float t = 1.0f - dot(in.local, in.local);
    if (t <= 0.0f) discard_fragment();
    return u.splat.y * t * t * t * float4(1.0f, in.carried);
}

constexpr sampler slice_sampler(filter::linear, address::clamp_to_edge);

// One thread per column of the cover texture, top to bottom: the metres of
// water over each of its texels. It has half the field's resolution, and
// each texel reads the mean of the four field texels under it.
kernel void particle_slice_cover(
    texture2d<float, access::sample> field [[texture(0)]],
    texture2d<float, access::write> cover [[texture(1)]],
    constant ParticleSliceUniforms& u [[buffer(0)]],
    uint column [[thread_position_in_grid]]
) {
    if (column >= cover.get_width()) return;
    const uint rows = cover.get_height();
    const float2 texel = 1.0f / float2(cover.get_width(), rows);
    const float metres = u.tank.y * texel.y;
    float above = 0.0f;
    for (uint row = 0u; row < rows; ++row) {
        const float water = saturate(field.sample(slice_sampler, (float2(column, row) + 0.5f) * texel, level(0.0f)).r) * metres;
        cover.write(float4(above + 0.5f * water), uint2(column, row));
        above += water;
    }
}

// The share of a kernel centred `s` from a wall that the wall cuts off:
// the integral of (1 − r²)³ over the part of the unit disc beyond the wall.
inline float slice_cut(float s, float radius) {
    const float q = s / radius;
    if (q >= 1.0f) return 0.0f;
    const float span = 0.5f * (1.0f - q);
    const float mid = 0.5f * (1.0f + q);
    const float2 node = span * float2(0.3399810436f, 0.8611363116f);
    const float2 lower = mid - node;
    const float2 upper = mid + node;
    const float2 values = pow(max(1.0f - lower * lower, 0.0f), float2(3.5f)) + pow(max(1.0f - upper * upper, 0.0f), float2(3.5f));
    return (128.0f / (35.0f * M_PI_F)) * span * dot(values, float2(0.6521451549f, 0.3478548451f));
}

// The field at a point of the tank, with the density made whole where a
// wall cuts the kernels off, so the body of water reaches the glass.
inline float4 slice_field(texture2d<float> field, float2 uv, constant ParticleSliceUniforms& u) {
    const float2 fromLow = clamp(uv, 0.0f, 1.0f) * u.tank.xy;
    const float2 fromLowFlipped = float2(fromLow.x, u.tank.y - fromLow.y);
    const float whole = (1.0f - slice_cut(fromLowFlipped.x, u.splat.x) - slice_cut(u.tank.x - fromLowFlipped.x, u.splat.x))
        * (1.0f - slice_cut(fromLowFlipped.y, u.splat.x) - slice_cut(u.tank.y - fromLowFlipped.y, u.splat.x));
    return field.sample(slice_sampler, uv) / max(whole, 0.2f);
}

inline float3 slice_tonemap(float3 col) {
    return 1.0f - exp(-1.15f * col);
}

fragment float4 particle_slice_frag(
    FullscreenOut in [[stage_in]],
    texture2d<float> field [[texture(0)]],
    texture2d<float> cover [[texture(1)]],
    constant ParticleSliceUniforms& u [[buffer(0)]]
) {
    const float3 stage = float3(0.022, 0.042, 0.084);
    const float2 metres = float2(in.uv.x - u.pane.x, u.pane.y - in.uv.y) / u.pane.zw;
    const float2 halfTank = 0.5f * u.tank.xy;
    const float pixel = u.splat.w;
    const float2 beyond = abs(metres) - halfTank;
    const float outside = max(beyond.x, beyond.y);
    const float height = saturate(metres.y / u.tank.y + 0.5f);

    // The air in the tank: the stage's blue, lifted a little towards the top.
    float3 col = stage;
    if (outside < 0.0f) {
        col = mix(stage, float3(0.085, 0.150, 0.250), 0.30f + 0.40f * height);

        const float2 uv = float2(metres.x / u.tank.x + 0.5f, 0.5f - metres.y / u.tank.y);
        const float4 f = slice_field(field, uv, u);
        const float density = f.r;
        const float2 velocity = f.gb / max(f.r, 1e-4f);
        const float speed = length(velocity) / u.splat.z;
        const float fullness = f.a / max(f.r, 1e-4f);

        // The field's gradient, in units in which it is about one across the surface.
        const float2 reach = 1.5f * u.tank.zw;
        const float gx = slice_field(field, uv + float2(reach.x, 0.0f), u).r - slice_field(field, uv - float2(reach.x, 0.0f), u).r;
        const float gy = slice_field(field, uv - float2(0.0f, reach.y), u).r - slice_field(field, uv + float2(0.0f, reach.y), u).r;
        const float2 gradient = float2(gx, gy) * u.splat.x / (2.0f * reach * u.tank.xy);

        const float body = smoothstep(0.30f, 0.42f, density);
        const float skin = 1.0f - smoothstep(0.40f, 0.95f, density);
        const float fast = smoothstep(0.25f, 0.95f, speed);
        const bool data = (u.flags.x & 1u) != 0u;

        float3 water;
        if (data) {
            water = amplitude_colormap(0.12f + 0.88f * speed);
        } else {
            // Light comes from above and is absorbed on the way down: the more
            // water over a point, the darker it is. The cover is averaged
            // sideways, as light spreads, so that spray casts no hard shadow.
            const float2 aside = float2(6.0f * u.tank.z, 0.0f);
            const float over = 0.30f * cover.sample(slice_sampler, uv).r
                + 0.22f * (cover.sample(slice_sampler, uv + aside).r + cover.sample(slice_sampler, uv - aside).r)
                + 0.13f * (cover.sample(slice_sampler, uv + 2.5f * aside).r + cover.sample(slice_sampler, uv - 2.5f * aside).r);
            const float light = exp(-over / (0.10f * u.tank.y));

            // A rounded edge: the normal leans out of the water near the surface and faces the viewer inside.
            const float3 N = normalize(float3(-gradient * 1.6f * skin, 1.0f));
            const float3 sun = normalize(float3(-0.55f, 0.62f, 0.56f));
            const float lit = max(dot(N, sun), 0.0f);
            const float3 deep = float3(0.010, 0.066, 0.135);
            const float3 scatter = float3(0.030, 0.360, 0.400);
            water = (deep + scatter * (0.10f + 0.80f * light + 0.30f * fast)) * (0.50f + 1.10f * lit);
            // The sky in the rounded edge, and the sun's glint on it.
            const float rim = pow(1.0f - N.z, 2.0f);
            water = mix(water, float3(0.62, 0.74, 0.84), 0.60f * rim * smoothstep(-0.2f, 0.5f, N.y));
            water += float3(1.00, 0.90, 0.72) * 1.2f * pow(max(dot(N, normalize(sun + float3(0.0f, 0.0f, 1.0f))), 0.0f), 60.0f) * skin;
            // Foam where fast water is thin: at a breaking surface and in the churn after an impact.
            const float thin = max(skin, 1.0f - smoothstep(0.60f, 0.90f, fullness));
            water = mix(water, float3(0.86, 0.90, 0.92) * (0.62f + 0.48f * lit), 0.80f * fast * thin);
            water = slice_tonemap(water * 1.7f);
        }
        col = mix(col, water, body);

        // Water too thin to be a body: spray.
        const float spray = smoothstep(0.03f, 0.20f, density) * (1.0f - body);
        const float3 mist = data ? amplitude_colormap(0.12f + 0.88f * speed) : mix(float3(0.40, 0.66, 0.78), float3(0.90, 0.94, 0.96), fast);
        col = mix(col, mist, 0.85f * spray);
    }

    // The glass: a line two pixels wide around the tank, heavier along the floor, with a tick every metre.
    const float out_px = outside / pixel;
    const float glass = (1.0f - smoothstep(1.5f, 2.5f, out_px)) * step(0.0f, outside);
    const bool floorSide = beyond.y > beyond.x && metres.y < 0.0f;
    col = mix(col, float3(0.56, 0.68, 0.80), glass * (floorSide ? 0.85f : 0.45f));
    if (floorSide && out_px > 2.5f && out_px < 7.5f && beyond.x < 0.0f) {
        const float along = metres.x + halfTank.x;
        const float tick = abs(along - round(along)) / pixel;
        col = mix(col, float3(0.56, 0.68, 0.80), 0.5f * (1.0f - smoothstep(0.5f, 1.3f, tick)));
    }
    return float4(col, 1.0f);
}
