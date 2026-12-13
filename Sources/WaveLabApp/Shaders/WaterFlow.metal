// The flow view of the Water page: a fluid seen from above. Two inks carried
// by the water show the flow; the data view shows vorticity, with the
// velocity as streaks over it.

// Matches FlowUniforms in WaterFlowDrawer.swift.
struct FlowUniforms {
    float2 viewport;        // of the pane, in pixels
    float2 lengths;         // of the box, in metres
    float2 obstacle;        // centre of the round obstacle, metres from the box centre
    float obstacleRadius;   // zero for none
    float scale;            // pixels per metre
    float speedScale;       // a speed that counts as large
    float vorticityScale;   // a vorticity that counts as large
    uint nx;
    uint ny;
    uint flags;             // 1: data view, 2: the box is periodic and drawn repeated
};

constant float3 flow_deep = float3(0.020, 0.040, 0.082);
constant float3 flow_cyan = float3(0.22, 0.76, 1.00);
constant float3 flow_gold = float3(1.00, 0.66, 0.22);
constant float3 flow_orange = float3(1.00, 0.50, 0.34);
constant float3 flow_solid = float3(0.105, 0.135, 0.195);

// The cell picture at a point of the box given in [0, 1], interpolated
// between cell centres. A periodic box wraps; a walled one clamps.
static inline float4 flow_cells(device const float4* cells, float2 at, constant FlowUniforms& U) {
    const float2 f = at * float2(U.nx, U.ny) - 0.5f;
    const float2 base = floor(f);
    const float2 t = f - base;
    int2 lo = int2(base), hi = lo + 1;
    const int2 last = int2(U.nx, U.ny) - 1;
    if (U.flags & 2u) {
        lo &= last;
        hi &= last;
    } else {
        lo = clamp(lo, int2(0), last);
        hi = clamp(hi, int2(0), last);
    }
    return mix(mix(cells[lo.y * int(U.nx) + lo.x], cells[lo.y * int(U.nx) + hi.x], t.x),
               mix(cells[hi.y * int(U.nx) + lo.x], cells[hi.y * int(U.nx) + hi.x], t.x), t.y);
}

static inline uint flow_cell_index(float2 at, constant FlowUniforms& U) {
    const int2 cell = clamp(int2(at * float2(U.nx, U.ny)), int2(0), int2(U.nx, U.ny) - 1);
    return uint(cell.y) * U.nx + uint(cell.x);
}

// How dense each ink looks for the amount of it in a cell.
static inline float2 flow_density(float4 cell) {
    return 1.0f - exp(-2.6f * saturate(cell.xy));
}

// Ink in water: each ink screens its colour over the dark water, and the
// slope of the ink's density is lit from the upper left so that folds read
// as folds.
static inline float3 flow_ink(device const float4* cells, float2 at, float4 here, constant FlowUniforms& U) {
    const float2 density = flow_density(here);
    const float2 texel = 1.0f / float2(U.nx, U.ny);
    const float2 east = flow_density(flow_cells(cells, at + float2(texel.x, 0.0f), U));
    const float2 north = flow_density(flow_cells(cells, at + float2(0.0f, texel.y), U));
    const float2 slope = float2(east.x + east.y, north.x + north.y) - (density.x + density.y);
    const float light = 1.0f + 0.9f * clamp(dot(slope, float2(-0.7f, 0.7f)), -0.35f, 0.35f);
    const float3 water = flow_deep * (1.0f + 0.55f * at.y);
    const float3 inked = 1.0f - (1.0f - water) * (1.0f - 0.92f * flow_cyan * density.x) * (1.0f - 0.92f * flow_gold * density.y);
    return mix(water, inked * light, saturate(4.0f * (density.x + density.y)));
}

// Vorticity on a diverging map: dark where the water does not turn, orange
// to white where it turns anticlockwise, blue to white where clockwise.
static inline float3 flow_vorticity(float vorticity, constant FlowUniforms& U) {
    const float w = vorticity / U.vorticityScale;
    const float t = pow(saturate(fabs(w)), 0.7f);
    const float3 hue = w > 0.0f ? flow_orange : float3(0.20, 0.62, 1.00);
    const float3 colour = mix(flow_deep * 0.8f, hue, smoothstep(0.0f, 0.62f, t));
    return mix(colour, float3(1.0f, 0.98f, 0.94f), 0.8f * smoothstep(0.62f, 1.0f, t));
}

// A streak along the velocity at the centre of each square of a pixel grid:
// thin at its tail, thick at its head, longer where the water is faster.
static inline float flow_streak(device const float2* flow, float2 pixel, float unit, constant FlowUniforms& U) {
    const float spacing = 30.0f * unit;
    const float2 centre = (floor(pixel / spacing) + 0.5f) * spacing;
    const float2 metres = float2(centre.x - 0.5f * U.viewport.x, 0.5f * U.viewport.y - centre.y) / U.scale;
    float2 at = metres / U.lengths + 0.5f;
    if (U.flags & 2u) {
        at = fract(at);
    } else if (any(at < 0.0f) || any(at > 1.0f)) {
        return 0.0f;
    }
    const float2 velocity = flow[flow_cell_index(at, U)];
    const float speed = length(velocity);
    const float reach = 0.45f * spacing * saturate(speed / (1.3f * U.speedScale));
    if (reach < 0.75f * unit) return 0.0f;
    const float2 along = float2(velocity.x, -velocity.y) / speed;
    const float2 offset = pixel - centre;
    const float s = clamp(dot(offset, along), -reach, reach);
    const float width = unit * mix(0.35f, 1.5f, (s + reach) / (2.0f * reach));
    return 1.0f - smoothstep(width - 0.5f * unit, width + 0.7f * unit, length(offset - s * along));
}

fragment float4 flow_frag(
    FullscreenOut in [[stage_in]],
    device const float4* cells [[buffer(0)]],
    device const float2* flow [[buffer(1)]],
    constant FlowUniforms& U [[buffer(2)]]
) {
    const float2 pixel = in.uv * U.viewport;
    // About one for a pane on a standard display and two on a dense one.
    const float unit = max(1.0f, U.viewport.y / 520.0f);
    const float2 metres = float2(pixel.x - 0.5f * U.viewport.x, 0.5f * U.viewport.y - pixel.y) / U.scale;
    const float2 box = metres / U.lengths + 0.5f;
    const bool repeated = (U.flags & 2u) != 0u;
    const bool outside = any(box < 0.0f) || any(box > 1.0f);
    if (outside && !repeated) return float4(0.022, 0.042, 0.084, 1.0);
    const float2 at = repeated ? fract(box) : box;

    const float4 here = flow_cells(cells, at, U);
    float3 colour;
    if (U.flags & 1u) {
        colour = flow_vorticity(here.z, U);
        colour = mix(colour, float3(1.0f), 0.62f * flow_streak(flow, pixel, unit, U));
    } else {
        colour = flow_ink(cells, at, here, U);
    }

    // Solid cells, then the round obstacle drawn from its true outline.
    if (cells[flow_cell_index(at, U)].w >= 2.0f) colour = flow_solid;
    if (U.obstacleRadius > 0.0f) {
        const float2 fromCentre = (at - 0.5f) * U.lengths - U.obstacle;
        const float edge = (length(fromCentre) - U.obstacleRadius) * U.scale;
        const float3 body = flow_solid * (1.25f + 0.5f * dot(fromCentre / U.obstacleRadius, float2(-0.5f, 0.5f)));
        colour = mix(colour, body, saturate(0.5f - edge / unit));
        colour = mix(colour, float3(0.62, 0.72, 0.86), 0.9f * (1.0f - smoothstep(0.5f * unit, 1.5f * unit, fabs(edge + 0.5f * unit))));
    }

    // The edge of the box, and copies of a periodic box held back a little.
    const float2 toEdge = min(fract(box), 1.0f - fract(box)) * U.lengths * U.scale;
    const float border = 1.0f - smoothstep(0.5f * unit, 1.5f * unit, min(toEdge.x, toEdge.y));
    if (outside) colour *= 0.5f;
    colour = mix(colour, float3(0.62, 0.72, 0.86), (repeated ? 0.22f : 0.45f) * border);
    return float4(colour, 1.0);
}
