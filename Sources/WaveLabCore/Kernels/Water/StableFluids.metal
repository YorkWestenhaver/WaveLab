// Stable Fluids (Stam, 1999) as a client of the FFT core: incompressible flow
// in two dimensions with two inks carried along.
//
//     u_t + (u . grad) u = -grad p + nu lap u,    div u = 0
//
// The grid is staggered. Cell (i, j) holds u on its west face and v on its
// south face, as one float2, and the inks at its centre, so that the flux out
// of a cell is a difference of four stored numbers and a pressure gradient
// lands exactly on a face. Positions are in cells: u(i, j) sits at
// (i, j + 1/2), v(i, j) at (i + 1/2, j) and the inks at (i + 1/2, j + 1/2).
// Neighbours wrap around the lattice.
//
// Advection (kernels 3 and 4) traces every value back along the flow and
// interpolates, then corrects with a trace forward (MacCormack) and clamps
// the velocity to the values interpolated from, so no step length is
// unstable. Projection
// removes the flux out of every cell: in a periodic box by one multiplication
// per wavevector between two transforms (kernel 6), with walls by the shared
// pressure solver between kernels 8 and 9.
//
// Advecting and then projecting loses energy at first order in the step: the
// pressure that turns the flow acts only at the end. So a step is two half
// steps with a reflection between them (Zehnder, Narain and Thomaszewski,
// 2018), which is second order:
//   1. advect u half a step by itself, giving a;
//   2. project a, giving the mid-step flow m, and reflect: r = 2 m - a;
//   3. advect r half a step by m, and the ink a whole step by m;
//   4. diffuse a whole step and project.
//
// A cell's kind is a byte, read as PressureSolver does: 0 fluid, 1 open,
// 2 a solid at rest, 3 a solid moving with the stream (the inlet, and the
// walls of a tunnel seen from the obstacle).

// The fluid does its k-space work in its own kernel, so the hooks pass through.
static inline float2 wl_on_load(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) { return v; }
static inline float2 wl_on_kspace(float2 v, uint flat, constant WLLattice& L, uint flags, constant float* c) { return v; }
static inline float2 wl_on_store(float2 v, uint flat, device const float2* aux, constant WLLattice& L, uint flags, constant float* c) { return v; }

#define FLUID_BINS 48u
#define FLUID_SOLID 2u
#define FLUID_STREAM 3u

#define FLUID_CYLINDER 0u
#define FLUID_TURBULENCE 1u
#define FLUID_VORTEX_PAIR 2u
#define FLUID_JET 3u
#define FLUID_TAYLOR_GREEN 4u

// Matches FluidUniforms in StableFluidsSolver.swift.
struct FluidParams {
    float cellsPerSpeed;    // cells the velocity is traced back per unit of speed
    float inkCellsPerSpeed; // the same for the ink; zero leaves the ink alone
    float diffusion;        // nu dt / h^2, for the sweeps
    float viscousTime;      // nu dt, for the periodic box
    float relaxation;       // over-relaxation of the diffusion sweeps
    float speed;            // U: the stream, or the scale of the starting flow
    float cell;             // h, metres
    float invBinWidth;      // spectrum shells per unit of wavenumber
    float peak;             // wavenumber the turbulence starts around
    uint scenario;
    uint walled;            // 1 when some cell is not fluid
    uint colour;            // the half of the checkerboard a sweep relaxes
    uint seed;
    uint reflect;           // 1 when the projection also writes the reflected flow
    uint pad0;
    uint pad1;
    float4 obstacle;        // centre x, centre y, radius of the cylinder, metres
    float4 stir;            // centre x, centre y, radius of a stir, metres
    float2 push;            // velocity a stir adds at its centre
    float2 ink;             // ink a stir adds at its centre
};

static inline uint fl_site(int x, int y, constant WLLattice& L) {
    return ((uint(y) & L.mask[1]) << L.shift[1]) | (uint(x) & L.mask[0]);
}

static inline float2 fl_extent(constant WLLattice& L) { return float2(L.mask[0] + 1u, L.mask[1] + 1u); }

// Metres from the centre of the box of a point given in cells.
static inline float2 fl_metres(float2 cells, constant WLLattice& L) {
    return (cells / fl_extent(L) - 0.5f) * L.length.xy;
}

// A field interpolated between four sites, and the range of those four.
struct FluidSample {
    float2 value;
    float2 low;
    float2 high;
};

// `at` is in units of sites of the field, so the caller has already taken
// off where in its cell the field sits.
static inline FluidSample fl_sample(device const float2* field, float2 at, constant WLLattice& L) {
    const float2 base = floor(at);
    const float2 t = at - base;
    const int x = int(base.x), y = int(base.y);
    const float2 a = field[fl_site(x, y, L)], b = field[fl_site(x + 1, y, L)];
    const float2 c = field[fl_site(x, y + 1, L)], d = field[fl_site(x + 1, y + 1, L)];
    FluidSample s;
    s.value = mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
    s.low = min(min(a, b), min(c, d));
    s.high = max(max(a, b), max(c, d));
    return s;
}

// The velocity at the three places a cell stores something.
struct FluidFlow {
    float2 atU;       // at the west face
    float2 atV;       // at the south face
    float2 atCentre;
};

static inline FluidFlow fl_flow(device const float2* velocity, int x, int y, constant WLLattice& L) {
    const float2 c = velocity[fl_site(x, y, L)];
    const float2 w = velocity[fl_site(x - 1, y, L)], e = velocity[fl_site(x + 1, y, L)];
    const float2 s = velocity[fl_site(x, y - 1, L)], n = velocity[fl_site(x, y + 1, L)];
    const float2 nw = velocity[fl_site(x - 1, y + 1, L)], se = velocity[fl_site(x + 1, y - 1, L)];
    FluidFlow f;
    f.atU = float2(c.x, 0.25f * (c.y + w.y + n.y + nw.y));
    f.atV = float2(0.25f * (c.x + e.x + s.x + se.x), c.y);
    f.atCentre = 0.5f * float2(c.x + e.x, c.y + n.y);
    return f;
}

// A face that touches a solid moves with it: with the stream when every
// solid it touches does, and not at all otherwise. `west` and `south` are
// the kinds of the cells across the two faces this cell stores.
static inline float2 fl_wall(float2 v, uint here, uint west, uint south, float stream) {
    if (max(here, west) >= FLUID_SOLID) v.x = (here == FLUID_SOLID || west == FLUID_SOLID) ? 0.0f : stream;
    if (max(here, south) >= FLUID_SOLID) v.y = 0.0f;
    return v;
}

// ---------------------------------------------------------------------------
// Starting states. Each scenario is a base flow that is a function of height
// alone, plus the curl of a periodic stream function taken by differences
// between cell corners, so every starting flow has no flux out of any cell.
// ---------------------------------------------------------------------------

// The planar jet: a band of width `w` moving at the stream speed.
static inline float fl_jet(float y, constant WLLattice& L, constant FluidParams& P) {
    const float w = 0.1f * L.length.y, edge = 0.012f * L.length.y;
    // Clamped, because tanh overflows to NaN for large arguments.
    return 0.5f * P.speed * (tanh(clamp((y + 0.5f * w) / edge, -20.0f, 20.0f)) - tanh(clamp((y - 0.5f * w) / edge, -20.0f, 20.0f)));
}

static inline float fl_base(float y, constant WLLattice& L, constant FluidParams& P) {
    return P.scenario == FLUID_CYLINDER ? P.speed : (P.scenario == FLUID_JET ? fl_jet(y, L, P) : 0.0f);
}

// A dipole of radius `r` at `centre` that carries itself along `heading`.
static inline float fl_dipole(float2 x, float2 centre, float2 heading, float r, constant WLLattice& L) {
    float2 d = x - centre;
    d -= L.length.xy * rint(d / L.length.xy);
    return (heading.x * d.y - heading.y * d.x) * exp(-0.5f * dot(d, d) / (r * r));
}

static inline float fl_stream(float2 x, constant WLLattice& L, constant FluidParams& P) {
    const float2 turn = 2.0f * M_PI_F / L.length.xy;
    switch (P.scenario) {
    case FLUID_TAYLOR_GREEN: {
        // One wavelength along the height: the gravest mode of a square box.
        const float k = turn.y;
        return P.speed / k * cos(k * x.x) * cos(k * x.y);
    }
    case FLUID_VORTEX_PAIR: {
        // Two dipoles sent at each other, a little off centre.
        const float r = 0.055f * L.length.y;
        const float2 offset = float2(0.25f * L.length.x, 0.012f * L.length.y);
        return 2.4f * P.speed * (fl_dipole(x, -offset, float2(1.0f, 0.0f), r, L) + fl_dipole(x, offset, float2(-1.0f, 0.0f), r, L));
    }
    case FLUID_JET: {
        // Two wavelengths that do not divide one another, so the rolls differ.
        const float envelope = exp(-0.5f * x.y * x.y / (0.01f * L.length.y * L.length.y));
        return 0.012f * P.speed * L.length.y * envelope * (cos(4.0f * turn.x * x.x) + 0.6f * sin(7.0f * turn.x * x.x + 1.3f));
    }
    case FLUID_CYLINDER: {
        // A weak swirl just behind the cylinder, so shedding does not wait for round-off.
        const float r = P.obstacle.z;
        const float2 d = x - (P.obstacle.xy + float2(2.0f * r, 0.4f * r));
        return 0.2f * P.speed * r * exp(-0.5f * dot(d, d) / (r * r));
    }
    default:
        return 0.0f;
    }
}

// What a cell is.
static inline uint fl_kind(uint2 cell, float2 centre, constant WLLattice& L, constant FluidParams& P) {
    if (P.scenario != FLUID_CYLINDER) return 0u;
    if (cell.x == L.mask[0]) return 1u;
    if (cell.x == 0u || cell.y == 0u || cell.y == L.mask[1]) return FLUID_STREAM;
    return distance(centre, P.obstacle.xy) < P.obstacle.z ? FLUID_SOLID : 0u;
}

// A fine line of ink every `period` metres: 1 on the line, 0 between.
static inline float fl_lines(float x, float period, float width) {
    const float d = fabs(fract(x / period + 0.5f) - 0.5f) * period;
    return 1.0f - smoothstep(0.5f * width, width, d);
}

// The two inks at the centre of a cell.
static inline float2 fl_ink(float2 x, float psi, uint kind, constant WLLattice& L, constant FluidParams& P) {
    const float h = P.cell;
    const float side = L.length.y;
    switch (P.scenario) {
    case FLUID_CYLINDER: {
        // The cylinder bleeds one ink from its upper half and the other from
        // its lower half; the inlet lays fine streaks of both.
        const float above = step(P.obstacle.y, x.y);
        if (kind == FLUID_SOLID) return float2(above, 1.0f - above);
        const float streak = 0.55f * fl_lines(x.y - P.obstacle.y, side / 12.0f, max(2.0f * h, 0.006f * side));
        const float margin = smoothstep(0.02f * side, 0.06f * side, 0.5f * side - fabs(x.y));
        return streak * margin * float2(above, 1.0f - above);
    }
    case FLUID_TAYLOR_GREEN: {
        // Stripes across the vortices, one ink where the flow turns each way.
        const float stripes = fl_lines(x.x + x.y, side / 8.0f, 0.03f * side);
        return stripes * float2(step(0.0f, psi), step(psi, 0.0f));
    }
    case FLUID_VORTEX_PAIR: {
        const float r = 0.055f * side;
        const float core = saturate(fabs(psi) / (0.6f * 2.4f * P.speed * r));
        const float grid = 0.22f * max(fl_lines(x.x, side / 10.0f, max(1.5f * h, 0.004f * side)), fl_lines(x.y, side / 10.0f, max(1.5f * h, 0.004f * side)));
        const float2 dipoles = smoothstep(0.08f, 0.5f, core) * float2(step(0.0f, psi), step(psi, 0.0f));
        return max(dipoles, grid * float2(step(x.x, 0.0f), step(0.0f, x.x)));
    }
    case FLUID_JET: {
        const float jet = fl_jet(x.y, L, P) / P.speed;
        const float lines = 0.4f * fl_lines(x.x, side / 10.0f, max(1.5f * h, 0.004f * side));
        return float2(lines * (1.0f - jet), jet);
    }
    default: {
        // Turbulence: a broad band of each ink with clear water between, so
        // that the eddies fray the bands long before the inks meet.
        const float across = x.x / L.length.x;
        const float2 fromBand = fabs(float2(across + 0.25f, across - 0.25f));
        return 1.0f - smoothstep(0.10f, 0.13f, fromBand);
    }
    }
}

// ---------------------------------------------------------------------------
// 1. Turbulence starts in k-space: a random stream function whose flow has
//    the energy spectrum E(k) = 4 U^2 k^3 / kp^4 exp(-2 k^2 / kp^2), so that
//    the mean square speed is U^2. The inverse transform's real part is the
//    stream function at the cell corners.
// ---------------------------------------------------------------------------
kernel void fluid_seed_spectrum(
    device float2* stream [[buffer(0)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 k = wl_kvec_spectral(gid, L).xy;
    const float k2 = dot(k, k);
    float2 a = float2(0.0f);
    if (k2 > 0.0f) {
        const uint h1 = wl_pcg(gid ^ (P.seed * 0x9E3779B9u));
        const uint h2 = wl_pcg(h1 + 0x85EBCA6Bu);
        const float u1 = (float(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float u2 = float(h2 >> 8) * (1.0f / 16777216.0f);
        const float2 dk = 2.0f * M_PI_F / L.length.xy;
        // Mean square of each stream amplitude; half of it survives taking the real part.
        const float variance = 8.0f * P.speed * P.speed * dk.x * dk.y * exp(-2.0f * k2 / (P.peak * P.peak)) / (M_PI_F * P.peak * P.peak * P.peak * P.peak);
        float c;
        const float s = sincos(2.0f * M_PI_F * u2, c);
        a = sqrt(-variance * log(u1)) * float2(c, s);
    }
    stream[gid] = a;
}

// ---------------------------------------------------------------------------
// 2. The starting velocity, inks and kinds.
// ---------------------------------------------------------------------------
kernel void fluid_seed(
    device float2* velocity [[buffer(0)]],
    device float2* dye [[buffer(1)]],
    device const float2* stream [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device uchar* kinds [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const float2 corner = float2(x, y);
    float here, east, north;
    if (P.scenario == FLUID_TURBULENCE) {
        here = stream[gid].x;
        east = stream[fl_site(x + 1, y, L)].x;
        north = stream[fl_site(x, y + 1, L)].x;
    } else {
        here = fl_stream(fl_metres(corner, L), L, P);
        east = fl_stream(fl_metres(corner + float2(1.0f, 0.0f), L), L, P);
        north = fl_stream(fl_metres(corner + float2(0.0f, 1.0f), L), L, P);
    }
    const float2 centre = fl_metres(corner + 0.5f, L);
    const uint kind = fl_kind(uint2(x, y), centre, L, P);
    const uint west = fl_kind(uint2((x - 1) & int(L.mask[0]), y), fl_metres(corner + float2(-0.5f, 0.5f), L), L, P);
    const uint south = fl_kind(uint2(x, (y - 1) & int(L.mask[1])), fl_metres(corner + float2(0.5f, -0.5f), L), L, P);
    const float2 flow = float2(fl_base(centre.y, L, P) + (north - here) / P.cell, -(east - here) / P.cell);
    velocity[gid] = fl_wall(flow, kind, west, south, P.speed);
    dye[gid] = fl_ink(centre, here, kind, L, P);
    kinds[gid] = uchar(kind);
}

// ---------------------------------------------------------------------------
// 3. Advection, first half: every stored value of `velocity` and `dye` traced
//    back along the flow `carrier`.
// ---------------------------------------------------------------------------
kernel void fluid_advect_predict(
    device const float2* velocity [[buffer(0)]],
    device const float2* dye [[buffer(1)]],
    device float2* velocityOut [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device float2* dyeOut [[buffer(5)]],
    device const float2* carrier [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const float2 site = float2(x, y);
    const FluidFlow f = fl_flow(carrier, x, y, L);
    const float k = P.cellsPerSpeed;
    velocityOut[gid] = float2(fl_sample(velocity, site - k * f.atU, L).value.x, fl_sample(velocity, site - k * f.atV, L).value.y);
    if (P.inkCellsPerSpeed != 0.0f) dyeOut[gid] = fl_sample(dye, site - P.inkCellsPerSpeed * f.atCentre, L).value;
}

// ---------------------------------------------------------------------------
// 4. Advection, second half (MacCormack): trace the prediction forward again;
//    half of what that fails to give back is the error of the first trace.
//    The corrected velocity is clamped to the four values the first trace
//    interpolated between, which keeps the flow stable for any step. In a
//    periodic box the ink is not clamped: it cannot feed back on itself, and
//    clipping the dips the correction leaves beside a fine line would add ink
//    at every step (a fifth more in four seconds, measured), where the bare
//    correction keeps the total to a few parts in a thousand.
// ---------------------------------------------------------------------------
static inline float2 fl_correct(device const float2* predicted, float2 site, float2 own, float2 predictedOwn, float2 shift, constant WLLattice& L) {
    return predictedOwn + 0.5f * (own - fl_sample(predicted, site + shift, L).value);
}

static inline float2 fl_correct_clamped(device const float2* before, device const float2* predicted, float2 site, float2 own, float2 predictedOwn,
                                        float2 shift, constant WLLattice& L) {
    const FluidSample source = fl_sample(before, site - shift, L);
    return clamp(fl_correct(predicted, site, own, predictedOwn, shift, L), source.low, source.high);
}

kernel void fluid_advect_correct(
    device const float2* velocity [[buffer(0)]],
    device const float2* dye [[buffer(1)]],
    device const float2* velocityPredicted [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device const float2* dyePredicted [[buffer(5)]],
    device const uchar* kinds [[buffer(6)]],
    device const float2* carrier [[buffer(7)]],
    device float2* velocityOut [[buffer(8)]],
    device float2* dyeOut [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const float2 site = float2(x, y);
    const FluidFlow f = fl_flow(carrier, x, y, L);
    const float k = P.cellsPerSpeed;
    const float2 own = velocity[gid];
    const float2 predicted = velocityPredicted[gid];
    float2 flow = float2(fl_correct_clamped(velocity, velocityPredicted, site, own, predicted, k * f.atU, L).x,
                         fl_correct_clamped(velocity, velocityPredicted, site, own, predicted, k * f.atV, L).y);
    const uint here = kinds[gid];
    if (P.walled != 0u) flow = fl_wall(flow, here, kinds[fl_site(x - 1, y, L)], kinds[fl_site(x, y - 1, L)], P.speed);
    velocityOut[gid] = flow;
    if (P.inkCellsPerSpeed != 0.0f) {
        const float2 shift = P.inkCellsPerSpeed * f.atCentre;
        // A solid keeps its ink, which is how an inlet or an obstacle feeds
        // it to the flow. With solids the ink is clamped after all: the step
        // in ink at a wall never moves on, and unclamped it rings.
        dyeOut[gid] = here >= FLUID_SOLID ? dye[gid]
            : (P.walled != 0u ? fl_correct_clamped(dye, dyePredicted, site, dye[gid], dyePredicted[gid], shift, L)
                              : fl_correct(dyePredicted, site, dye[gid], dyePredicted[gid], shift, L));
    }
}

// ---------------------------------------------------------------------------
// 5. A stir: a push and a blot of ink with a Gaussian footprint.
// ---------------------------------------------------------------------------
static inline float fl_footprint(float2 cells, constant WLLattice& L, constant FluidParams& P) {
    float2 d = fl_metres(cells, L) - P.stir.xy;
    if (P.walled == 0u) d -= L.length.xy * rint(d / L.length.xy);
    return exp(-0.5f * dot(d, d) / (P.stir.z * P.stir.z));
}

kernel void fluid_stir(
    device float2* velocity [[buffer(0)]],
    device float2* dye [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device const uchar* kinds [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const float2 site = float2(x, y);
    float2 flow = velocity[gid] + P.push * float2(fl_footprint(site + float2(0.0f, 0.5f), L, P), fl_footprint(site + float2(0.5f, 0.0f), L, P));
    const uint here = kinds[gid];
    if (P.walled != 0u) flow = fl_wall(flow, here, kinds[fl_site(x - 1, y, L)], kinds[fl_site(x, y - 1, L)], P.speed);
    velocity[gid] = flow;
    // Ink is added only up to full strength, and nothing else about it changes.
    const float2 ink = dye[gid];
    if (here < FLUID_SOLID) dye[gid] = ink + P.ink * fl_footprint(site + 0.5f, L, P) * saturate(1.0f - ink);
}

// ---------------------------------------------------------------------------
// 6. Periodic box: diffusion and projection of a transformed velocity field,
//    both exact. The field is w = u + i v, so its transform W mixes the
//    transforms of u and v; they are separated with W(-k). The projection
//    removes the flux out of every cell as the grid measures it: with
//    a = exp(i kx h) - 1 and c = exp(i ky h) - 1 the flux is a U + c V, and
//    the part of (U, V) along (conj a, conj c) is what carries it.
// ---------------------------------------------------------------------------
static inline float2 fl_mul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
static inline float2 fl_conj(float2 a) { return float2(a.x, -a.y); }

// exp(i theta) - 1, without the cancellation at small theta.
static inline float2 fl_step_factor(float theta) {
    float c;
    const float s = sincos(0.5f * theta, c);
    return 2.0f * s * float2(-s, c);
}

kernel void fluid_project_spectral(
    device const float2* spectrum [[buffer(0)]],
    device float2* projected [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const float2 k = wl_kvec_spectral(gid, L).xy;
    const float2 w = spectrum[gid];
    const float2 mirrored = fl_conj(spectrum[wl_mirror_spectral(gid, L)]);
    float2 u = 0.5f * (w + mirrored);
    const float2 difference = 0.5f * (w - mirrored);
    float2 v = float2(difference.y, -difference.x);
    const float2 a = fl_step_factor(k.x * P.cell);
    const float2 c = fl_step_factor(k.y * P.cell);
    const float size = dot(a, a) + dot(c, c);
    if (size > 0.0f) {
        const float2 flux = (fl_mul(a, u) + fl_mul(c, v)) / size;
        u -= fl_mul(fl_conj(a), flux);
        v -= fl_mul(fl_conj(c), flux);
    }
    projected[gid] = exp(-P.viscousTime * dot(k, k)) * (u + float2(-v.y, v.x));
}

// Periodic box: the reflection of the advected flow in the mid-step flow.
kernel void fluid_reflect(
    device const float2* middle [[buffer(0)]],
    device float2* advected [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    advected[gid] = 2.0f * middle[gid] - advected[gid];
}

// ---------------------------------------------------------------------------
// 7. Walls: one over-relaxed sweep of implicit diffusion over one colour of
//    the checkerboard, (1 + 4 a) u - a (sum of neighbours) = advected u with
//    a = nu dt / h^2. Faces on a solid keep the solid's velocity, which the
//    advected field already holds, and that is what makes the wall no-slip.
//    Dispatched over half a row by the rows.
// ---------------------------------------------------------------------------
kernel void fluid_diffuse(
    device const float2* advected [[buffer(0)]],
    device const float2* neighbours [[buffer(1)]],
    device const float2* previous [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device float2* velocityOut [[buffer(5)]],
    device const uchar* kinds [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const int y = int(gid.y);
    const int x = int((gid.x << 1) | ((gid.y + P.colour) & 1u));
    if (uint(x) > L.mask[0] || gid.y > L.mask[1]) return;
    const uint i = fl_site(x, y, L);
    const float2 source = advected[i];
    const float2 around = neighbours[fl_site(x - 1, y, L)] + neighbours[fl_site(x + 1, y, L)] + neighbours[fl_site(x, y - 1, L)] + neighbours[fl_site(x, y + 1, L)];
    float2 flow = mix(previous[i], (source + P.diffusion * around) / (1.0f + 4.0f * P.diffusion), P.relaxation);
    const uint here = kinds[i];
    if (max(here, uint(kinds[fl_site(x - 1, y, L)])) >= FLUID_SOLID) flow.x = source.x;
    if (max(here, uint(kinds[fl_site(x, y - 1, L)])) >= FLUID_SOLID) flow.y = source.y;
    velocityOut[i] = flow;
}

// ---------------------------------------------------------------------------
// 8. Walls: the flux out of each cell, the pressure solver's right-hand side.
// ---------------------------------------------------------------------------
kernel void fluid_flux(
    device const float2* velocity [[buffer(0)]],
    device float* flux [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const float2 c = velocity[gid];
    flux[gid] = velocity[fl_site(x + 1, y, L)].x - c.x + velocity[fl_site(x, y + 1, L)].y - c.y;
}

// ---------------------------------------------------------------------------
// 9. Walls: take the pressure difference off every face between two cells
//    that are not solid. The solver leaves zero in cells that are not fluid.
//    With P.reflect the reflected flow, which is the same with twice the
//    difference taken off, is written as well.
// ---------------------------------------------------------------------------
kernel void fluid_subtract_gradient(
    device const float2* velocity [[buffer(0)]],
    device const float* pressure [[buffer(1)]],
    device float2* velocityOut [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device float2* reflected [[buffer(5)]],
    device const uchar* kinds [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= L.total) return;
    const int x = int(gid & L.mask[0]);
    const int y = int(gid >> L.shift[1]);
    const uint west = fl_site(x - 1, y, L), south = fl_site(x, y - 1, L);
    const uint here = kinds[gid];
    float2 gradient = float2(0.0f);
    if (max(here, uint(kinds[west])) < FLUID_SOLID) gradient.x = pressure[gid] - pressure[west];
    if (max(here, uint(kinds[south])) < FLUID_SOLID) gradient.y = pressure[gid] - pressure[south];
    const float2 flow = velocity[gid];
    velocityOut[gid] = flow - gradient;
    if (P.reflect != 0u) reflected[gid] = flow - 2.0f * gradient;
}

// ---------------------------------------------------------------------------
// 10. The picture and the sums over the box. Per cell: (ink, ink, vorticity
//     in 1/s, kind) and the velocity at the centre. Per block of 256 cells:
//     (sum of u^2 + v^2, sum of vorticity squared in cells, largest flux out
//     of a fluid cell, largest speed squared).
// ---------------------------------------------------------------------------
kernel void fluid_pack(
    device const float2* velocity [[buffer(0)]],
    device const float2* dye [[buffer(1)]],
    device float4* picture [[buffer(2)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    device float4* partialOut [[buffer(5)]],
    device const uchar* kinds [[buffer(6)]],
    device float2* flowOut [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float4 sums[256];
    float4 mine = float4(0.0f);
    if (gid < L.total) {
        const int x = int(gid & L.mask[0]);
        const int y = int(gid >> L.shift[1]);
        float2 v[3][3];
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) v[j][i] = velocity[fl_site(x + i - 1, y + j - 1, L)];
        }
        // Circulation round each corner of the cell, in cells.
        const float sw = v[1][1].y - v[1][0].y - v[1][1].x + v[0][1].x;
        const float se = v[1][2].y - v[1][1].y - v[1][2].x + v[0][2].x;
        const float nw = v[2][1].y - v[2][0].y - v[2][1].x + v[1][1].x;
        const float ne = v[2][2].y - v[2][1].y - v[2][2].x + v[1][2].x;
        const float2 centre = 0.5f * float2(v[1][1].x + v[1][2].x, v[1][1].y + v[2][1].y);
        const uint kind = kinds[gid];
        const float flux = kind == 0u ? fabs(v[1][2].x - v[1][1].x + v[2][1].y - v[1][1].y) : 0.0f;
        picture[gid] = float4(dye[gid], 0.25f * (sw + se + nw + ne) / P.cell, float(kind));
        flowOut[gid] = centre;
        mine = float4(dot(v[1][1], v[1][1]), sw * sw, flux, dot(centre, centre));
    }
    sums[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float4 a = sums[tid], b = sums[tid + stride];
            sums[tid] = float4(a.xy + b.xy, max(a.zw, b.zw));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partialOut[tgId] = sums[0];
}

// ---------------------------------------------------------------------------
// 11. Periodic box: |W|^2 of the projected spectrum in equal-width shells of
//     |k|, one row of the lattice per thread. `wl_reduce_rows` sums the rows.
//     The shell sums of |W|^2 are those of |U|^2 + |V|^2, since the cross
//     term changes sign between k and -k.
// ---------------------------------------------------------------------------
kernel void fluid_spectrum_rows(
    device const float2* spectrum [[buffer(0)]],
    device float* rows [[buffer(1)]],
    constant WLLattice& L [[buffer(3)]],
    constant FluidParams& P [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row > L.mask[1]) return;
    float histogram[FLUID_BINS];
    for (uint b = 0; b < FLUID_BINS; ++b) histogram[b] = 0.0f;
    const float ky = wl_kvec_spectral(row << L.shift[1], L).y;
    const uint bits = popcount(L.mask[0]);
    const float dk = 2.0f * M_PI_F / L.length.x;
    for (uint x = 0; x <= L.mask[0]; ++x) {
        const float2 w = spectrum[(row << L.shift[1]) | x];
        // The transform leaves each axis in bit-reversed order.
        const uint m = wl_bitrev(x, bits);
        const float kx = dk * (m <= (L.mask[0] >> 1) ? float(m) : float(m) - float(L.mask[0] + 1u));
        const uint bin = uint(length(float2(kx, ky)) * P.invBinWidth);
        if (bin < FLUID_BINS) histogram[bin] += dot(w, w);
    }
    for (uint b = 0; b < FLUID_BINS; ++b) rows[row * FLUID_BINS + b] = histogram[b];
}
