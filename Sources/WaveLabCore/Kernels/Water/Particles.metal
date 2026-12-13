// Position-based fluids (Macklin and Mueller, 2013) as a client of the cell index.
//
// Water is a set of particles of equal mass. A step moves every particle
// under gravity, then moves the particles again, in one or more passes, so
// that none sits in water denser than water at rest; the velocity is
// whatever carried a particle from its old place to its new one.
//
//     x* = x + dt v + dt^2 g
//     C_i = rho_i / rho_0 - 1 <= 0,     rho_i / rho_0 = sum_j W(|x_i - x_j|)
//     lambda_i = -C_i / (omega sum_k |grad_k C_i|^2)
//     dx_i = sum_j (lambda_i + lambda_j + s_ij) grad W(x_i - x_j)
//     v = (x* - x) / dt
//
// W is the poly6 kernel, scaled so that particles on the rest lattice sum to
// one; gradients use the spiky kernel, which does not vanish between close
// neighbours. s_ij is the paper's tensile correction, a short-range push that
// stops particles pairing up. A wall counts as water at rest beyond it, so a
// particle at a wall sees the density it would see inside the body, and is
// neither drawn to the wall nor able to pass it.
//
// Two things differ from the paper. There, a particle short of rest density
// pulls its neighbours in as hard as a particle over it pushes them out. Here
// the multipliers are summed over the passes of a step and the sum is kept
// at or below zero, so the constraint only ever pushes: a pass may take back
// what an earlier one overdid, but never pull. Water at a free surface is
// then free to leave it as spray. And the Newton step of a multiplier is
// divided by omega, because all particles take their steps at once; the
// paper softens it with a constant added to the denominator.
//
// Positions and velocities are float4 with w unused. In a slice z stays zero.

// Matches ParticleUniforms in ParticleFluidSolver.swift.
struct PBFParams {
    float4 lo;          // xyz: the tank's lowest corner, metres; w: smoothing radius h
    float4 hi;          // xyz: its highest corner; w: step length, seconds
    float4 gravity;     // xyz: metres per second squared; w: 1 / step length
    float4 jet;         // the pump: x and z of its axis, its radius, how far above the floor it reaches
    uint count;
    uint dimension;     // 2: a slice; 3: a tank
    float poly;         // poly6 weight at zero distance
    float spiky;        // size of the spiky gradient at zero distance
    float epsilon;      // keeps the multiplier of a particle without neighbours finite
    float relax;        // a multiplier is the Newton step over this
    float tensile;      // size of the tensile correction, as a lambda
    float tensileNorm;  // 1 / the poly6 shape at the correction's reference distance
    float wallScale;    // density of the water a wall stands for, per unit of the half-space integral
    float wallPower;    // exponent of that integral's integrand
    float xsph;         // share of the neighbours' velocity a particle takes per step
    float margin;       // the closest a particle comes to a wall
    float maxSpeed;
    float jetSpeed;
    float pad0;
    float pad1;
};

// Matches ParticlePush in ParticleFluidSolver.swift.
struct PBFPush {
    float4 centre;      // xyz; w: radius
    float4 velocity;    // xyz: velocity to drag towards; w: share of it taken at the centre
    float4 burst;       // x: speed of the burst at the centre
};

#define PBF_PROFILE_BINS 128u
#define PBF_PROFILE_LEVELS 65535.0f
// The share of the space around a particle that other particles must fill for it to count
// as part of the body of water.
#define PBF_BODY_DENSITY 0.55f

static inline float3 pbf_contain(float3 p, constant PBFParams& P) {
    return clamp(p, P.lo.xyz + P.margin, P.hi.xyz - P.margin);
}

// The velocity a step starts from: inside the pump's column it is drawn towards the jet's.
static inline float3 pbf_driven(float3 x, float3 v, constant PBFParams& P) {
    const float2 off = x.xz - P.jet.xy;
    if (P.jetSpeed > 0.0f && dot(off, off) < P.jet.z * P.jet.z && x.y - P.lo.y < P.jet.w) {
        return mix(v, float3(0.0f, P.jetSpeed, 0.0f), saturate(40.0f * P.hi.w));
    }
    return v;
}

static inline float3 pbf_predicted(float3 x, float3 v, constant PBFParams& P) {
    return pbf_contain(x + P.hi.w * (v + P.hi.w * P.gravity.xyz), P);
}

// Unit vector from particle j to particle i. Two particles on the same point
// part along a direction their indices pick.
static inline float3 pbf_direction(float3 d, float r, uint i, uint j, float h) {
    if (r > 1e-6f * h) return d / r;
    const uint hash = (min(i, j) * 0x9E3779B9u) ^ (max(i, j) * 0x85EBCA6Bu);
    float c;
    const float s = sincos(float(hash >> 8) * (2.0f * M_PI_F / 16777216.0f), c);
    return ((i < j) ? 1.0f : -1.0f) * float3(c, s, 0.0f);
}

// What a wall `s` away adds to a particle's density, and how that changes
// with s. The wall stands for water at rest filling the half-space behind it:
// the integral of the poly6 kernel over the part of its support beyond the
// wall, by four-point Gauss-Legendre quadrature.
static inline float2 pbf_wall(float s, constant PBFParams& P) {
    const float q = s / P.lo.w;
    if (q >= 1.0f) return float2(0.0f);
    const float span = 0.5f * (1.0f - q);
    const float mid = 0.5f * (1.0f + q);
    const float2 node = span * float2(0.3399810436f, 0.8611363116f);
    const float2 lower = mid - node;
    const float2 upper = mid + node;
    const float2 values = pow(max(1.0f - lower * lower, 0.0f), float2(P.wallPower)) + pow(max(1.0f - upper * upper, 0.0f), float2(P.wallPower));
    const float integral = span * dot(values, float2(0.6521451549f, 0.3478548451f));
    return P.wallScale * float2(integral, -pow(max(1.0f - q * q, 0.0f), P.wallPower) / P.lo.w);
}

// What the walls do to a particle at `p`.
struct PBFWalls {
    float density;      // the density of the water the walls stand for
    float3 gradient;    // how that density changes as the particle moves
    float3 slope;       // the same for each pair of facing walls alone, as if the others were not there
    float3 open;        // per axis, the share of the kernel that the walls along the other axes leave in the tank
};

// Each pair of facing walls leaves a share of the kernel inside the tank.
// In a corner the shares multiply, so the water behind two walls is not
// counted twice where it overlaps.
static inline PBFWalls pbf_walls(float3 p, constant PBFParams& P) {
    float3 inside = float3(1.0f);
    float3 slope = float3(0.0f);
    for (uint axis = 0u; axis < P.dimension; ++axis) {
        const float2 low = pbf_wall(p[axis] - P.lo[axis], P);
        const float2 high = pbf_wall(P.hi[axis] - p[axis], P);
        inside[axis] = 1.0f - low.x - high.x;
        slope[axis] = low.y - high.y;
    }
    PBFWalls walls;
    walls.open = float3(inside.y * inside.z, inside.x * inside.z, inside.x * inside.y);
    walls.density = 1.0f - inside.x * inside.y * inside.z;
    walls.gradient = slope * walls.open;
    walls.slope = slope;
    return walls;
}

// ---------------------------------------------------------------------------
// 1. Count the particles into the cells of where gravity would carry them.
// ---------------------------------------------------------------------------
kernel void pbf_predict(
    device const float4* position [[buffer(0)]],
    device const float4* velocity [[buffer(1)]],
    device uint* cells [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    constant PBFParams& P [[buffer(4)]],
    device atomic_uint* counts [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const float3 x = position[i].xyz;
    cells[i] = cell_count(pbf_predicted(x, pbf_driven(x, velocity[i].xyz, P), P), counts, G);
}

// ---------------------------------------------------------------------------
// 2. Move every particle to its slot in cell order: where it was, how fast it
//    was going and where gravity would carry it.
// ---------------------------------------------------------------------------
kernel void pbf_sort(
    device const float4* position [[buffer(0)]],
    device const float4* velocity [[buffer(1)]],
    device const uint* cells [[buffer(2)]],
    constant PBFParams& P [[buffer(4)]],
    device atomic_uint* counts [[buffer(5)]],
    device const uint* starts [[buffer(6)]],
    device float4* sortedPosition [[buffer(7)]],
    device float4* sortedVelocity [[buffer(8)]],
    device float4* predicted [[buffer(9)]],
    device float* multiplier [[buffer(10)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const uint slot = cell_claim(cells[i], counts, starts);
    const float3 x = position[i].xyz;
    const float3 v = pbf_driven(x, velocity[i].xyz, P);
    sortedPosition[slot] = float4(x, 0.0f);
    sortedVelocity[slot] = float4(v, 0.0f);
    predicted[slot] = float4(pbf_predicted(x, v, P), 0.0f);
    multiplier[slot] = 0.0f;
}

// ---------------------------------------------------------------------------
// 3. One pass of the density constraint, first half: each particle's density
//    and the change it asks of its multiplier, written beside its position.
// ---------------------------------------------------------------------------
kernel void pbf_lambda(
    device const float4* predicted [[buffer(0)]],
    device float4* solved [[buffer(1)]],
    device const uint* starts [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    constant PBFParams& P [[buffer(4)]],
    device float* multiplier [[buffer(10)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const float3 p = predicted[i].xyz;
    const float h = P.lo.w;
    const float invH = 1.0f / h;
    const float h2 = h * h;
    float density = 0.0f;
    float3 gradient = float3(0.0f);
    float squares = 0.0f;
    CELL_FOR_NEIGHBOURS(j, p, starts, G)
        const float3 d = p - predicted[j].xyz;
        const float r2 = dot(d, d);
        if (r2 < h2) {
            const float t = 1.0f - r2 * invH * invH;
            density += P.poly * t * t * t;
            if (j != i) {
                const float r = sqrt(r2);
                const float u = 1.0f - r * invH;
                const float slope = P.spiky * u * u;
                gradient -= slope * pbf_direction(d, r, i, j, h);
                squares += slope * slope;
            }
        }
    CELL_END_NEIGHBOURS
    const PBFWalls walls = pbf_walls(p, P);
    density += walls.density;
    gradient += walls.gradient;
    // A Newton step towards rest density, shortened because the neighbours
    // take theirs at the same time, and cut off where the sum of the steps so
    // far would start to pull.
    const float sum = multiplier[i];
    const float change = min((1.0f - density) / (P.relax * (dot(gradient, gradient) + squares) + P.epsilon), -sum);
    multiplier[i] = sum + change;
    solved[i] = float4(p, change);
}

// The move that the multipliers ask of particle i. With `viscous`, also sums
// the neighbours' velocities relative to its own into `drift`.
static inline float3 pbf_correction(
    uint i, float4 self,
    device const float4* solved,
    device const uint* starts,
    constant CellGrid& G,
    constant PBFParams& P,
    device const float4* velocity,
    const bool viscous,
    thread float3& drift
) {
    const float h = P.lo.w;
    const float invH = 1.0f / h;
    const float h2 = h * h;
    float3 own = float3(0.0f);
    if (viscous) own = velocity[i].xyz;
    float3 delta = float3(0.0f);
    CELL_FOR_NEIGHBOURS(j, self.xyz, starts, G)
        const float4 other = solved[j];
        const float3 d = self.xyz - other.xyz;
        const float r2 = dot(d, d);
        if (r2 < h2 && j != i) {
            const float r = sqrt(r2);
            const float t = 1.0f - r2 * invH * invH;
            const float shape = t * t * t;
            float close = shape * P.tensileNorm;
            close *= close;
            const float u = 1.0f - r * invH;
            delta -= (self.w + other.w - P.tensile * close * close) * P.spiky * u * u * pbf_direction(d, r, i, j, h);
            if (viscous) drift += P.poly * shape * (velocity[j].xyz - own);
        }
    CELL_END_NEIGHBOURS
    // The water a wall stands for mirrors the water in front of it. Square to
    // the wall it pushes back with the particle's own multiplier; along the
    // wall it adds its share to what the real neighbours do, without which
    // water at a wall would be held up by half its neighbours and sink.
    const PBFWalls walls = pbf_walls(self.xyz, P);
    return delta / walls.open + 2.0f * self.w * walls.slope;
}

// ---------------------------------------------------------------------------
// 4. One pass of the density constraint, second half: move the particles.
// ---------------------------------------------------------------------------
kernel void pbf_delta(
    device const float4* solved [[buffer(0)]],
    device float4* predicted [[buffer(1)]],
    device const uint* starts [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    constant PBFParams& P [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const float4 self = solved[i];
    float3 drift = float3(0.0f);
    predicted[i] = float4(pbf_contain(self.xyz + pbf_correction(i, self, solved, starts, G, P, solved, false, drift), P), 0.0f);
}

// ---------------------------------------------------------------------------
// 5. The last pass also ends the step: the new position, and the velocity
//    that led to it, smoothed towards the neighbours' (XSPH viscosity) as
//    they were moving when the step began.
// ---------------------------------------------------------------------------
kernel void pbf_finish(
    device const float4* solved [[buffer(0)]],
    device const uint* starts [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    constant PBFParams& P [[buffer(4)]],
    device const float4* sortedPosition [[buffer(7)]],
    device const float4* sortedVelocity [[buffer(8)]],
    device float4* position [[buffer(11)]],
    device float4* velocity [[buffer(12)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const float4 self = solved[i];
    float3 drift = float3(0.0f);
    const float3 p = pbf_contain(self.xyz + pbf_correction(i, self, solved, starts, G, P, sortedVelocity, true, drift), P);
    float3 v = (p - sortedPosition[i].xyz) * P.gravity.w + P.xsph * drift;
    const float speed2 = dot(v, v);
    if (speed2 > P.maxSpeed * P.maxSpeed) v *= P.maxSpeed * rsqrt(speed2);
    position[i] = float4(p, 0.0f);
    velocity[i] = float4(v, 0.0f);
}

// ---------------------------------------------------------------------------
// 6. Something from outside: drag the water near a point towards a velocity,
//    or burst it away from the point.
// ---------------------------------------------------------------------------
kernel void pbf_push(
    device const float4* position [[buffer(0)]],
    device float4* velocity [[buffer(1)]],
    constant PBFParams& P [[buffer(4)]],
    constant PBFPush& S [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.count) return;
    const float3 d = position[i].xyz - S.centre.xyz;
    const float r2 = dot(d, d);
    const float radius2 = S.centre.w * S.centre.w;
    if (r2 >= radius2) return;
    float weight = 1.0f - r2 / radius2;
    weight *= weight;
    float3 v = velocity[i].xyz;
    v += S.velocity.w * weight * (S.velocity.xyz - v);
    // Away from the point, and upwards, so that a tap under the surface throws water up.
    v += S.burst.x * weight * normalize(d + float3(0.0f, 0.5f * S.centre.w, 0.0f));
    velocity[i] = float4(v, 0.0f);
}

// ---------------------------------------------------------------------------
// 7. Measure. Per particle: its density as a share of rest density. Per block
//    of 256 particles: (sum of v^2 / 2, sum of height above the floor, sum of
//    density above rest density, largest v^2). Per column of the tank: the
//    top of the body of water.
// ---------------------------------------------------------------------------
kernel void pbf_profile_clear(
    device atomic_uint* profile [[buffer(6)]],
    uint bin [[thread_position_in_grid]]
) {
    if (bin < PBF_PROFILE_BINS) atomic_store_explicit(&profile[bin], 0u, memory_order_relaxed);
}

kernel void pbf_measure(
    device const float4* position [[buffer(0)]],
    device const float4* velocity [[buffer(1)]],
    device const uint* starts [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    constant PBFParams& P [[buffer(4)]],
    device float* densityOut [[buffer(5)]],
    device atomic_uint* profile [[buffer(6)]],
    device float4* partialOut [[buffer(7)]],
    uint i [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float3 sums[256];
    threadgroup float fastest[256];

    float3 sum = float3(0.0f);
    float speed2 = 0.0f;
    if (i < P.count) {
        const float3 p = position[i].xyz;
        const float h = P.lo.w;
        const float invH2 = 1.0f / (h * h);
        float density = 0.0f;
        CELL_FOR_NEIGHBOURS(j, p, starts, G)
            const float3 d = p - position[j].xyz;
            const float t = 1.0f - dot(d, d) * invH2;
            if (t > 0.0f) density += P.poly * t * t * t;
        CELL_END_NEIGHBOURS
        const float wall = pbf_walls(p, P).density;
        densityOut[i] = density + wall;

        const float3 v = velocity[i].xyz;
        speed2 = dot(v, v);
        const float height = p.y - P.lo.y;
        sum = float3(0.5f * speed2, height, max(density + wall - 1.0f, 0.0f));
        // In the body: the space the walls leave around the particle is mostly full of others.
        if (density > PBF_BODY_DENSITY * (1.0f - wall)) {
            const float across = (p.x - P.lo.x) / (P.hi.x - P.lo.x);
            const uint bin = min(uint(max(across, 0.0f) * float(PBF_PROFILE_BINS)), PBF_PROFILE_BINS - 1u);
            atomic_fetch_max_explicit(&profile[bin], uint(saturate(height / (P.hi.y - P.lo.y)) * PBF_PROFILE_LEVELS), memory_order_relaxed);
        }
    }
    sums[tid] = sum;
    fastest[tid] = speed2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            fastest[tid] = max(fastest[tid], fastest[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partialOut[tgId] = float4(sums[0], fastest[0]);
}
