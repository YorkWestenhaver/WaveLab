#include <metal_stdlib>
using namespace metal;

// No fused multiply-adds: a sum of products must round the same way when the
// flow is mirrored, so that a symmetric state stays symmetric to the last bit.
#pragma clang fp contract(off)

// Shallow water on a height field: the Saint-Venant equations over a bed b,
//
//     h_t + div(h u) = 0,
//     (h u)_t + div(h u u + g h^2 / 2) = -g h grad b,
//
// by a second-order finite-volume scheme: limited linear profiles in each
// cell, the central-upwind flux of Kurganov and Petrova (2007) through each
// face, and the hydrostatic reconstruction of Audusse et al. (2004) where the
// bed differs across a face. A cell holds the surface level w = h + b, the
// momentum h u and the bed under its centre. A lake at rest stays at rest,
// with or without a shore, and the depth never goes negative.
//
// One kernel evaluates a whole Runge-Kutta stage for a cell from its
// five-by-five cross of neighbours, so a face's flux is computed once by each
// of the two cells that share it, from the same numbers, and what leaves one
// enters the other. Levels are metres above the still-water level; the box is
// centred on the origin and closed by reflecting walls.

// Matches ShallowWaterUniforms in ShallowWaterSolver.swift.
struct SWParams {
    uint2 size;         // cells along x and y
    float2 cell;        // cell size
    float gravity;
    float dt;
    float blend;        // weight of the step's starting state in the stage's result
    float drag;         // g n^2, n the Manning coefficient; zero in the first stage
    float dry4;         // fourth power of the depth under which velocities are damped
    float foamKeep;     // what is left of old foam since the last picture
    uint scenario;
    float depth;        // still-water depth
    float height;       // how far the released water stands above the still level
    float slope;        // bed slope
    float2 pad;
    float4 hump;        // centre x, centre y, radius, height
};

#define SW_DAM 0u
#define SW_GAP 1u
#define SW_DROP 2u
#define SW_BEACH 3u
#define SW_ISLAND 4u
#define SW_TSUNAMI 5u

// Slopes are limited by minmod(theta a, (a + b) / 2, theta b). 1 is the most
// diffusive choice and 2 the least.
#define SW_THETA 1.3f
#define SW_BLOCK 256u
// Water thinner than this, in metres, is a film: it is left out of the
// greatest flow speed that is reported, though not out of the step's bound.
#define SW_FILM 0.01f

// ---------------------------------------------------------------------------
// The stencil's view of the grid.
// ---------------------------------------------------------------------------

// Where the stencil finds cell `at`: itself inside the box, its mirror image
// in the wall beyond it.
static inline int2 sw_inside(int2 at, int2 size) {
    return select(select(at, 2 * size - 1 - at, at >= size), -1 - at, at < 0);
}

// (w, h u, h v, b) of cell `at`. A mirror image moves the other way across its wall.
static inline float4 sw_cell(device const float4* field, int2 at, constant SWParams& P) {
    const int2 size = int2(P.size);
    const int2 in = sw_inside(at, size);
    const float4 u = field[in.y * size.x + in.x];
    return float4(u.x, select(u.yz, -u.yz, in != at), u.w);
}

// One over the depth, damped where the water is thin so that momentum over
// depth stays bounded (Kurganov and Petrova, eq. 2.17).
static inline float sw_per_depth(float h, float dry4) {
    const float h4 = (h * h) * (h * h);
    return M_SQRT2_F * h * rsqrt(h4 + max(h4, dry4));
}

// ---------------------------------------------------------------------------
// The scheme.
// ---------------------------------------------------------------------------

// A cell's state at its two edges along one axis, as (w, h, momentum along
// the axis, momentum across it).
struct SWEdges {
    float4 low;
    float4 high;
};

// Limited linear profiles of the surface, the depth and the momentum through
// a cell and its two neighbours. Each is given as (w, momentum along the
// axis, momentum across it, b). The limiter keeps the depth at both edges
// between the neighbours' depths, so it is never negative, and a level
// surface stays level whatever the bed does.
static inline SWEdges sw_reconstruct(float4 below, float4 here, float4 above) {
    const float4 q = float4(here.x, here.x - here.w, here.yz);
    const float4 back = q - float4(below.x, below.x - below.w, below.yz);
    const float4 ahead = float4(above.x, above.x - above.w, above.yz) - q;
    const float4 centred = 0.5f * (back + ahead);
    const float4 least = min(SW_THETA * min(back, ahead), centred);
    const float4 most = max(SW_THETA * max(back, ahead), centred);
    const float4 reach = 0.5f * (max(least, 0.0f) + min(most, 0.0f));
    return SWEdges{ q - reach, q + reach };
}

// What crosses a face, and what each side feels of it.
struct SWFace {
    float3 flux;    // of (h, momentum along the normal, momentum across it)
    float low;      // normal momentum flux less the hydrostatic pressure, on the low side
    float high;     // and on the high side
};

// The flux through a face from the edge states on its two sides. Each side's
// bed there is its w - h; the higher of the two cuts both columns off
// (hydrostatic reconstruction), so water below a bank does not flow through
// it, and the central-upwind flux joins what is left.
static inline SWFace sw_flux(float4 low, float4 high, constant SWParams& P) {
    const float sill = max(low.x - low.y, high.x - high.y);
    const float hL = max(low.x - sill, 0.0f);
    const float hR = max(high.x - sill, 0.0f);
    const float2 vL = low.zw * sw_per_depth(low.y, P.dry4);
    const float2 vR = high.zw * sw_per_depth(high.y, P.dry4);
    const float cL = sqrt(P.gravity * hL);
    const float cR = sqrt(P.gravity * hR);
    // The fastest waves leaving the face each way.
    const float fast = max(max(vL.x + cL, vR.x + cR), 0.0f);
    const float slow = min(min(vL.x - cL, vR.x - cR), 0.0f);
    const float width = fast - slow;
    const float pL = 0.5f * P.gravity * hL * hL;
    const float pR = 0.5f * P.gravity * hR * hR;
    const float3 uL = float3(hL, hL * vL);
    const float3 uR = float3(hR, hR * vR);
    const float3 fL = float3(uL.y, uL.y * vL.x + pL, uL.y * vL.y);
    const float3 fR = float3(uR.y, uR.y * vR.x + pR, uR.y * vR.y);
    SWFace face;
    face.flux = (fast * fL - slow * fR + (fast * slow) * (uR - uL)) * (width > 0.0f ? 1.0f / width : 0.0f);
    face.low = face.flux.y - pL;
    face.high = face.flux.y - pR;
    return face;
}

// The rate of change of (h, momentum along the axis, momentum across it) in
// a cell from the two faces that bound it along one axis. `inner` is the
// cell's own profile, `perSpacing` one over the distance between the faces,
// and `wallLow` and `wallHigh` say which of them are walls.
static inline float3 sw_axis_rate(SWEdges outerLow, SWEdges inner, SWEdges outerHigh, bool wallLow, bool wallHigh, float perSpacing, constant SWParams& P) {
    SWFace faceLow = sw_flux(outerLow.high, inner.low, P);
    SWFace faceHigh = sw_flux(inner.high, outerHigh.low, P);
    // Nothing crosses a wall; only its pressure acts.
    if (wallLow) faceLow.flux.xz = 0.0f;
    if (wallHigh) faceHigh.flux.xz = 0.0f;
    // Inside the cell the water is pushed down the slope of its own surface.
    const float tilt = 0.5f * P.gravity * (inner.low.y + inner.high.y) * (inner.low.x - inner.high.x);
    return float3(faceLow.flux.x - faceHigh.flux.x, faceLow.high - faceHigh.low + tilt, faceLow.flux.z - faceHigh.flux.z) * perSpacing;
}

// The rate of change of (w, h u, h v) in cell `at`, whose state is `here`.
static inline float3 sw_rate(device const float4* field, int2 at, float4 here, constant SWParams& P) {
    const int2 size = int2(P.size);
    const float2 perCell = 1.0f / P.cell;

    // Along x.
    const float4 west2 = sw_cell(field, at - int2(2, 0), P);
    const float4 west = sw_cell(field, at - int2(1, 0), P);
    const float4 east = sw_cell(field, at + int2(1, 0), P);
    const float4 east2 = sw_cell(field, at + int2(2, 0), P);
    const float3 alongX = sw_axis_rate(sw_reconstruct(west2, west, here), sw_reconstruct(west, here, east), sw_reconstruct(here, east, east2),
                                       at.x == 0, at.x == size.x - 1, perCell.x, P);

    // Along y, with the two momentum components exchanged.
    const float4 south2 = sw_cell(field, at - int2(0, 2), P).xzyw;
    const float4 south = sw_cell(field, at - int2(0, 1), P).xzyw;
    const float4 north = sw_cell(field, at + int2(0, 1), P).xzyw;
    const float4 north2 = sw_cell(field, at + int2(0, 2), P).xzyw;
    const float3 alongY = sw_axis_rate(sw_reconstruct(south2, south, here.xzyw), sw_reconstruct(south, here.xzyw, north), sw_reconstruct(here.xzyw, north, north2),
                                       at.y == 0, at.y == size.y - 1, perCell.y, P);

    return alongX + alongY.xzy;
}

// ---------------------------------------------------------------------------
// 1. One stage of the two-stage strong-stability-preserving Runge-Kutta step:
//
//        next = blend * start + (1 - blend) * (field + dt * rate(field)).
//
//    The first stage has blend 0. The second has blend 1/2 and may write over
//    the starting state, which it reads at its own cell only.
// ---------------------------------------------------------------------------
kernel void sw_stage(
    device const float4* field [[buffer(0)]],
    device float4* next [[buffer(1)]],
    device const float4* start [[buffer(2)]],
    constant SWParams& P [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.size.x || gid.y >= P.size.y) return;
    const uint site = gid.y * P.size.x + gid.x;
    const float4 here = field[site];
    float3 u = here.xyz + P.dt * sw_rate(field, int2(gid), here, P);
    if (P.blend > 0.0f) u = mix(u, start[site].xyz, P.blend);
    // The scheme keeps the depth non-negative; this only removes rounding.
    u.x = max(u.x, here.w);
    if (P.drag > 0.0f) {
        // Manning friction, (h u)_t = -g n^2 |u| (h u) / h^(4/3), taken implicitly.
        const float h = u.x - here.w;
        const float h4 = (h * h) * (h * h);
        const float speed = length(u.yz) * sw_per_depth(h, P.dry4);
        u.yz /= 1.0f + P.dt * P.drag * speed * pow(max(h4, P.dry4), -1.0f / 3.0f);
    }
    next[site] = float4(u, here.w);
}

// ---------------------------------------------------------------------------
// 2. The picture and the sums, in blocks of 256 cells.
//
//    Each site of the picture becomes (surface level, 0, 0, foam). Foam
//    appears where the flow converges faster than a wave can carry the water
//    away, which is at a bore, and where water runs faster than its own
//    waves; it then fades in place.
//
//    Per block, two float4: (sum of depth, sum of h |u|^2 / 2, sum of
//    g (w^2 - max(b, 0)^2) / 2, greatest wave speed) and (greatest depth,
//    greatest flow speed outside films, 0, 0). The wave speed is
//    |u| + sqrt(g h) along either axis, widened by the jump to each
//    neighbour, so that it bounds the waves a step is about to make and not
//    only those already there.
// ---------------------------------------------------------------------------
struct SWColumn {
    float depth;
    float2 velocity;
    float celerity;
};

static inline SWColumn sw_column(device const float4* field, int2 at, constant SWParams& P) {
    const float4 u = sw_cell(field, at, P);
    SWColumn c;
    c.depth = max(u.x - u.w, 0.0f);
    c.velocity = u.yz * sw_per_depth(c.depth, P.dry4);
    c.celerity = sqrt(P.gravity * c.depth);
    return c;
}

static inline float sw_speed_bound(SWColumn a, SWColumn b, uint axis) {
    return max(abs(a.velocity[axis]) + a.celerity, abs(b.velocity[axis]) + b.celerity)
        + abs(a.celerity - b.celerity) + 0.5f * abs(a.velocity[axis] - b.velocity[axis]);
}

kernel void sw_measure(
    device const float4* field [[buffer(0)]],
    device float4* surface [[buffer(2)]],
    device float4* partialOut [[buffer(3)]],
    constant SWParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float4 sSums[SW_BLOCK];
    threadgroup float2 sPeaks[SW_BLOCK];

    float4 sums = float4(0.0f);
    float2 peaks = float2(0.0f);
    if (gid < P.size.x * P.size.y) {
        const int2 at = int2(int(gid % P.size.x), int(gid / P.size.x));
        const float w = field[gid].x;
        const float b = field[gid].w;
        const SWColumn here = sw_column(field, at, P);
        const SWColumn west = sw_column(field, at - int2(1, 0), P);
        const SWColumn east = sw_column(field, at + int2(1, 0), P);
        const SWColumn south = sw_column(field, at - int2(0, 1), P);
        const SWColumn north = sw_column(field, at + int2(0, 1), P);

        const float speed = length(here.velocity);
        const float bound = max(max(sw_speed_bound(here, west, 0), sw_speed_bound(here, east, 0)),
                                max(sw_speed_bound(here, south, 1), sw_speed_bound(here, north, 1)));
        const float land = max(b, 0.0f);
        sums = float4(here.depth, 0.5f * here.depth * speed * speed, 0.5f * P.gravity * (w * w - land * land), bound);
        peaks = float2(here.depth, here.depth > SW_FILM ? speed : 0.0f);

        // Convergence of the flow against the rate c / h at which a wave relieves it.
        const float closing = -0.5f * ((east.velocity.x - west.velocity.x) / P.cell.x + (north.velocity.y - south.velocity.y) / P.cell.y);
        const float breaking = closing * here.depth / max(here.celerity, 1e-6f);
        const float froude = speed / max(here.celerity, 1e-6f);
        const float fresh = max(smoothstep(0.25f, 0.9f, breaking), 0.8f * smoothstep(1.6f, 3.2f, froude));
        surface[gid] = float4(w, 0.0f, 0.0f, max(surface[gid].w * P.foamKeep, fresh));
    }
    sSums[tid] = sums;
    sPeaks[tid] = peaks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = SW_BLOCK / 2u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float4 a = sSums[tid], c = sSums[tid + stride];
            sSums[tid] = float4(a.xyz + c.xyz, max(a.w, c.w));
            sPeaks[tid] = max(sPeaks[tid], sPeaks[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partialOut[2u * tgId] = sSums[0];
        partialOut[2u * tgId + 1u] = float4(sPeaks[0], 0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// 3. Starting states. Each scenario is a bed and a surface over it; where the
//    scenario sends a wave shoreward the water under it moves as a simple
//    wave does, u = 2 (sqrt(g h) - sqrt(g h0)), so nothing travels back.
// ---------------------------------------------------------------------------

// Bed level at a point, metres above the still-water level.
static inline float sw_bed_at(float2 p, constant SWParams& P) {
    const float2 box = float2(P.size) * P.cell;
    const float ground = -P.depth;
    switch (P.scenario) {
    case SW_DAM:
        // Level under the reservoir, rising downstream of the dam.
        return ground + P.slope * max(p.x, 0.0f);
    case SW_GAP: {
        // The same floor with a wall across it, open in the middle.
        const bool wall = abs(p.x) < 0.015f * box.x && abs(p.y) > 0.09f * box.y;
        return wall ? 1.25f * P.height + 0.5f : ground + P.slope * max(p.x, 0.0f);
    }
    case SW_DROP:
        // A tilted floor: shallower towards +x.
        return ground + P.slope * p.x;
    case SW_BEACH:
        // A level shelf, then a plane beach.
        return ground + P.slope * max(p.x + 0.25f * box.x, 0.0f);
    case SW_ISLAND:
        // A cone standing on a level floor.
        return ground + P.slope * max(0.22f * box.x - length(p - float2(0.12f * box.x, 0.0f)), 0.0f);
    default: {
        // Deep water, a rise to a shelf a quarter as deep, and a coast with a bay in the middle.
        const float toe = (0.10f + 0.08f * cos(2.0f * M_PI_F * p.y / box.y)) * box.x;
        return ground + 0.75f * P.depth * smoothstep(-0.20f * box.x, -0.05f * box.x, p.x) + P.slope * max(p.x - toe, 0.0f);
    }
    }
}

// Surface level at a point at the start, where there is water.
static inline float sw_surface_at(float2 p, constant SWParams& P) {
    const float2 box = float2(P.size) * P.cell;
    switch (P.scenario) {
    case SW_DAM:
    case SW_GAP:
        return p.x < 0.0f ? P.height : 0.0f;
    case SW_DROP: {
        const float width = 0.05f * box.x;
        return P.height * exp(-0.5f * dot(p, p) / (width * width));
    }
    case SW_BEACH: {
        // Two wavelengths over the shelf, their crests bowed a little.
        const float along = (p.x + 0.47f * box.x - 0.02f * box.x * cos(2.0f * M_PI_F * p.y / box.y)) / (0.20f * box.x);
        const float window = sin(M_PI_F * saturate(along));
        return P.height * window * window * sin(4.0f * M_PI_F * along);
    }
    case SW_ISLAND: {
        // A solitary wave, as wide as its height and the depth make it.
        const float rate = sqrt(0.75f * P.height / max(P.depth * P.depth * P.depth, 1e-3f));
        const float fall = 1.0f / cosh(min(rate * (p.x + 0.30f * box.x), 20.0f));
        return P.height * fall * fall;
    }
    default: {
        const float fall = 1.0f / cosh(min((p.x + 0.34f * box.x) / (0.07f * box.x), 20.0f));
        return P.height * fall * fall;
    }
    }
}

kernel void sw_seed(
    device float4* field [[buffer(0)]],
    device float* bed [[buffer(1)]],
    device float4* surface [[buffer(2)]],
    constant SWParams& P [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.size.x || gid.y >= P.size.y) return;
    const uint site = gid.y * P.size.x + gid.x;
    const float2 centre = (float2(gid) + 0.5f - 0.5f * float2(P.size)) * P.cell;
    const float ground = sw_bed_at(centre, P);
    const float w = max(sw_surface_at(centre, P), ground);
    const float h = w - ground;
    float momentum = 0.0f;
    if (P.scenario >= SW_BEACH) {
        momentum = h * 2.0f * (sqrt(P.gravity * h) - sqrt(P.gravity * max(-ground, 0.0f)));
    }
    bed[site] = ground;
    field[site] = float4(w, momentum, 0.0f, ground);
    surface[site] = float4(w, 0.0f, 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------
// 4. A hump of water added at rest.
// ---------------------------------------------------------------------------
kernel void sw_add_hump(
    device float4* field [[buffer(0)]],
    constant SWParams& P [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.size.x || gid.y >= P.size.y) return;
    const uint site = gid.y * P.size.x + gid.x;
    const float2 offset = (float2(gid) + 0.5f - 0.5f * float2(P.size)) * P.cell - P.hump.xy;
    const float rise = P.hump.w * exp(-0.5f * dot(offset, offset) / (P.hump.z * P.hump.z));
    field[site].x = max(field[site].x + rise, field[site].w);
}
