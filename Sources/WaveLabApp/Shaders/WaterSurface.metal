// The water surface view: a block of sea under a sky. Appended to Common.metal.
//
// The picture buffer holds one float4 per lattice site: (height, sideways
// shift x, shift y, foam). Lengths are metres; `scale` turns them into world
// units and `vertical` exaggerates heights only.

struct WaterSurfaceUniforms {
    float4x4 viewProjection;
    float4x4 inverseViewProjection;
    float3 cameraPos;
    float scale;        // world units per metre
    float vertical;     // height exaggeration
    float reference;    // a height in metres that counts as large
    float depth;        // still-water depth in metres
    float3 sun;
    float2 lengths;     // metres
    uint nx;
    uint ny;
    uint mesh;
    uint flags;         // 1: colour by height in place of the lit sea
    float skirt;        // how far the block's sides reach down, world units
};

struct WaterOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;
    float side;         // 0 on the surface, 1 on the block's sides
    float top;          // world height of the surface above this point
};

inline float4 sample_surface(device const float4* surface, uint nx, uint ny, float2 uv) {
    const float2 f = fract(uv) * float2(nx, ny) - 0.5f;
    const float2 base = floor(f);
    const float2 t = f - base;
    const uint x0 = uint(int(base.x) + int(nx)) % nx;
    const uint y0 = uint(int(base.y) + int(ny)) % ny;
    const uint x1 = (x0 + 1u) % nx;
    const uint y1 = (y0 + 1u) % ny;
    return mix(mix(surface[y0 * nx + x0], surface[y0 * nx + x1], t.x), mix(surface[y1 * nx + x0], surface[y1 * nx + x1], t.x), t.y);
}

// World position of the surface above the point `grid` of the unit square.
inline float3 surface_position(device const float4* surface, constant WaterSurfaceUniforms& u, float2 grid) {
    const float4 s = sample_surface(surface, u.nx, u.ny, grid);
    const float2 metres = (grid - 0.5f) * u.lengths + s.yz;
    return float3(metres.x * u.scale, s.x * u.scale * u.vertical, metres.y * u.scale);
}

vertex WaterOut water_surface_vert(
    uint vid [[vertex_id]],
    device const float4* surface [[buffer(0)]],
    constant WaterSurfaceUniforms& u [[buffer(1)]]
) {
    const float2 grid = float2(vid % u.mesh, vid / u.mesh) / float(u.mesh - 1u);
    WaterOut out;
    out.worldPos = surface_position(surface, u, grid);
    out.position = u.viewProjection * float4(out.worldPos, 1.0f);
    out.uv = grid;
    out.side = 0.0f;
    out.top = out.worldPos.y;
    return out;
}

// The four sides of the block, each a strip of 2 * mesh vertices that hangs
// from the surface's edge.
vertex WaterOut water_skirt_vert(
    uint vid [[vertex_id]],
    device const float4* surface [[buffer(0)]],
    constant WaterSurfaceUniforms& u [[buffer(1)]]
) {
    const uint perEdge = 2u * u.mesh;
    const uint edge = vid / perEdge;
    const uint local = vid % perEdge;
    const float t = float(local >> 1) / float(u.mesh - 1u);
    const float2 grid = (edge == 0u) ? float2(t, 0.0f) : ((edge == 1u) ? float2(1.0f, t) : ((edge == 2u) ? float2(1.0f - t, 1.0f) : float2(0.0f, 1.0f - t)));
    const float3 top = surface_position(surface, u, grid);
    WaterOut out;
    out.worldPos = ((local & 1u) == 0u) ? top : float3(top.x, -u.skirt, top.z);
    out.position = u.viewProjection * float4(out.worldPos, 1.0f);
    out.uv = grid;
    out.side = 1.0f;
    out.top = top.y;
    return out;
}

// A clear late-afternoon sky: pale at the horizon, deep overhead, a warm
// glow around the sun.
inline float3 water_sky(float3 direction, float3 sun) {
    const float up = clamp(direction.y, 0.0f, 1.0f);
    float3 col = mix(float3(0.62, 0.74, 0.84), float3(0.08, 0.22, 0.47), pow(up, 0.55f));
    const float towards = max(dot(direction, sun), 0.0f);
    col += float3(1.00, 0.78, 0.52) * (0.22f * pow(towards, 24.0f) + 0.9f * pow(towards, 400.0f));
    return col;
}

inline float water_hash(float2 p) {
    return fract(sin(dot(p, float2(127.1f, 311.7f))) * 43758.5453f);
}

// Blue through white to amber, for signed heights.
inline float3 height_colormap(float x) {
    const float t = clamp(x, -1.0f, 1.0f);
    const float3 low = float3(0.05, 0.22, 0.62);
    const float3 mid = float3(0.93, 0.95, 0.97);
    const float3 high = float3(0.92, 0.50, 0.14);
    return (t < 0.0f) ? mix(mid, low, -t) : mix(mid, high, t);
}

inline float3 water_tonemap(float3 col) {
    return 1.0f - exp(-1.15f * col);
}

fragment float4 water_backdrop_frag(FullscreenOut in [[stage_in]], constant WaterSurfaceUniforms& u [[buffer(1)]]) {
    const float4 far = u.inverseViewProjection * float4(in.uv.x * 2.0f - 1.0f, 1.0f - in.uv.y * 2.0f, 1.0f, 1.0f);
    const float3 direction = normalize(far.xyz / far.w - u.cameraPos);
    // The sky above, and below the horizon the stage's own dark blue, so the
    // block of sea sits in the app's frame, not in a photograph.
    const float3 stage = float3(0.022, 0.042, 0.084);
    const float3 sky = water_tonemap(water_sky(float3(direction.x, max(direction.y, 0.0f), direction.z), u.sun));
    const float above = smoothstep(-0.02f, 0.10f, direction.y);
    return float4(mix(stage, mix(stage, sky, 0.55f), above), 1.0f);
}

fragment float4 water_surface_frag(
    WaterOut in [[stage_in]],
    device const float4* surface [[buffer(0)]],
    constant WaterSurfaceUniforms& u [[buffer(1)]]
) {
    const float3 deep = float3(0.012, 0.080, 0.150);
    const float3 scatter = float3(0.030, 0.360, 0.400);
    const float3 shallows = float3(0.060, 0.420, 0.400);
    const float shallow = exp(-u.depth / 6.0f);
    const float3 body = mix(deep, shallows, 0.6f * shallow);

    if (in.side > 0.5f) {
        // A cut through the water: lit near the surface, dark below.
        const float below = clamp((in.top - in.worldPos.y) / max(u.skirt, 1e-3f), 0.0f, 1.0f);
        const float3 col = mix(body + 0.55f * scatter, 0.45f * body, pow(below, 0.6f));
        return float4(water_tonemap(col * 1.6f), 1.0f);
    }

    // Slopes from the neighbouring sites, corrected for the sideways shift.
    const float2 texel = 1.0f / float2(u.nx, u.ny);
    const float2 spacing = u.lengths * texel;
    const float4 centre = sample_surface(surface, u.nx, u.ny, in.uv);
    const float4 east = sample_surface(surface, u.nx, u.ny, in.uv + float2(texel.x, 0.0f));
    const float4 west = sample_surface(surface, u.nx, u.ny, in.uv - float2(texel.x, 0.0f));
    const float4 north = sample_surface(surface, u.nx, u.ny, in.uv + float2(0.0f, texel.y));
    const float4 south = sample_surface(surface, u.nx, u.ny, in.uv - float2(0.0f, texel.y));
    const float stretchX = max(1.0f + (east.y - west.y) / (2.0f * spacing.x), 0.25f);
    const float stretchY = max(1.0f + (north.z - south.z) / (2.0f * spacing.y), 0.25f);
    // Slopes are steepened for lighting only, the way a relief map is
    // shaded, so that low swells still read. The geometry stays to scale.
    const float relief = 2.5f * u.vertical;
    const float slopeX = relief * (east.x - west.x) / (2.0f * spacing.x * stretchX);
    const float slopeY = relief * (north.x - south.x) / (2.0f * spacing.y * stretchY);
    const float3 N = normalize(float3(-slopeX, 1.0f, -slopeY));
    const float3 V = normalize(u.cameraPos - in.worldPos);
    const float height = centre.x / max(u.reference, 1e-4f);
    const float lit = max(dot(N, u.sun), 0.0f);

    if ((u.flags & 1u) != 0u) {
        float3 col = height_colormap(height * 0.9f) * (0.50f + 0.75f * lit);
        const float2 g = abs(fract(in.uv * 16.0f - 0.5f) - 0.5f) / max(fwidth(in.uv * 16.0f), float2(1e-4f));
        col = mix(col, float3(0.10, 0.16, 0.26), (1.0f - clamp(min(g.x, g.y), 0.0f, 1.0f)) * 0.22f);
        return float4(clamp(col, 0.0f, 1.0f), 1.0f);
    }

    // Reflection of the sky, weighted by Fresnel; the rest comes from below.
    const float facing = max(dot(N, V), 0.0f);
    const float fresnel = 0.02f + 0.98f * pow(1.0f - facing, 5.0f);
    float3 R = reflect(-V, N);
    R.y = abs(R.y) + 0.02f;
    const float3 reflected = water_sky(normalize(R), u.sun);

    // Light scattered back out of the water: more through thin crests, and
    // more where the surface leans towards the sun.
    const float crest = smoothstep(-0.2f, 1.2f, height);
    const float through = pow(max(dot(V, -reflect(u.sun, float3(0.0f, 1.0f, 0.0f))), 0.0f), 3.0f);
    float3 below = body * (0.55f + 1.1f * lit) + scatter * (0.22f + 0.60f * crest) * (0.25f + 1.25f * lit);
    below += scatter * 0.9f * crest * through;

    float3 col = mix(below, reflected, fresnel);

    // The sun's glitter.
    const float3 H = normalize(u.sun + V);
    col += float3(1.00, 0.90, 0.72) * 7.0f * pow(max(dot(N, H), 0.0f), 900.0f);

    // Foam, broken up so it reads as bubbles and not as paint.
    const float speckle = 0.65f + 0.35f * water_hash(floor(in.uv * float2(u.nx, u.ny) * 2.0f));
    const float foam = smoothstep(0.05f, 0.75f, centre.w * speckle);
    col = mix(col, float3(0.86, 0.90, 0.92) * (0.55f + 0.55f * max(dot(N, u.sun), 0.0f)), foam * 0.9f);

    return float4(water_tonemap(col), 1.0f);
}
