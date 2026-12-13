#include <metal_stdlib>
using namespace metal;

// The pressure solve of an incompressible flow on a lattice of cells, by
// geometric multigrid. This file stands alone: it is not a client of the FFT
// core, and any grid method that needs a pressure (stable fluids, FLIP) drives
// it through PressureSolver.swift.
//
// The unknown is one pressure per fluid cell, in lattice units, with
//
//     sum over the four neighbours n that are not solid of (p_n - p_i) = b_i,
//
// where p_n = 0 in an open cell. b is the flux out of the cell through its
// four faces, and a caller then takes p_i - p_n off the face between i and n.
// Neighbours wrap around the lattice, so walls are rows of solid cells.
//
// A cell's kind is a byte: 0 fluid, 1 open (held at p = 0), 2 or more solid.
// From the kinds the solver builds, per cell, the links of its equation:
// a weight for each of the west, east, south and north faces, one where both
// cells are fluid and zero otherwise, and the number of open neighbours. A
// coarse cell is linked to its neighbour by the mean of the two fine faces
// between them and to the open cells by the sum of its children's links, so
// a face half blocked by a solid carries half the flux and a wall one cell
// thick still separates what it separated. A weight is stored as a count of
// fine faces and scaled by the level's 2^-level.
//
// One V(1,1) cycle: a red sweep and a black sweep, the residual summed onto
// the next coarser level, and the same on the way back up after the coarse
// correction is interpolated. The coarsest level is solved by over-relaxed
// sweeps inside a single threadgroup.

#define PRESSURE_OPEN 1u

// Matches PressureLevel in PressureSolver.swift.
struct PressureLevel {
    uint shiftY;    // log2 of the cells in a row
    uint maskX;     // cells in a row - 1
    uint maskY;     // rows - 1
    uint colour;    // the half of the checkerboard a sweep relaxes
    float scale;    // weight of one counted face, 2^-level
    float omega;    // over-relaxation of the coarsest solve
    uint sweeps;    // sweeps of the coarsest solve
    uint pad;
};

struct PressureLinks {
    uchar4 faces;   // west, east, south, north, in counts of fine faces
    float open;     // links to cells held at zero
};

static inline uint pr_site(uint x, uint y, constant PressureLevel& L) {
    return ((y & L.maskY) << L.shiftY) | (x & L.maskX);
}

// The cell's equation is  flux - diagonal p_i = b_i.
struct PressureRow {
    float flux;       // sum of weight times neighbouring pressure
    float diagonal;   // zero for a cell that is not fluid
};

static inline PressureRow pr_row(device const float* p, device const PressureLinks* links, uint x, uint y, constant PressureLevel& L) {
    const PressureLinks link = links[(y << L.shiftY) | x];
    const float4 w = float4(link.faces) * L.scale;
    PressureRow row;
    row.flux = w.x * p[pr_site(x - 1u, y, L)] + w.y * p[pr_site(x + 1u, y, L)] + w.z * p[pr_site(x, y - 1u, L)] + w.w * p[pr_site(x, y + 1u, L)];
    row.diagonal = w.x + w.y + w.z + w.w + link.open;
    return row;
}

// ---------------------------------------------------------------------------
// 1. Setup: the finest level's links from the caller's kinds.
// ---------------------------------------------------------------------------
kernel void pressure_links(
    device const uchar* kinds [[buffer(0)]],
    device PressureLinks* links [[buffer(1)]],
    constant PressureLevel& L [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x > L.maskX || gid.y > L.maskY) return;
    const uint neighbours[4] = { pr_site(gid.x - 1u, gid.y, L), pr_site(gid.x + 1u, gid.y, L), pr_site(gid.x, gid.y - 1u, L), pr_site(gid.x, gid.y + 1u, L) };
    const uint i = (gid.y << L.shiftY) | gid.x;
    PressureLinks link;
    link.faces = uchar4(0);
    link.open = 0.0f;
    if (kinds[i] == 0u) {
        for (uint n = 0; n < 4u; ++n) {
            const uint kind = kinds[neighbours[n]];
            link.faces[n] = uchar(kind == 0u);
            link.open += float(kind == PRESSURE_OPEN);
        }
    }
    links[i] = link;
}

// ---------------------------------------------------------------------------
// 2. Setup: the links of the next coarser level.
// ---------------------------------------------------------------------------
kernel void pressure_coarsen(
    device const PressureLinks* links [[buffer(0)]],
    device PressureLinks* coarse [[buffer(1)]],
    constant PressureLevel& L [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x > (L.maskX >> 1) || gid.y > (L.maskY >> 1)) return;
    const uint base = ((2u * gid.y) << L.shiftY) | (2u * gid.x);
    const PressureLinks sw = links[base], se = links[base + 1u], nw = links[base + L.maskX + 1u], ne = links[base + L.maskX + 2u];
    PressureLinks link;
    link.faces = uchar4(sw.faces.x + nw.faces.x, se.faces.y + ne.faces.y, sw.faces.z + se.faces.z, nw.faces.w + ne.faces.w);
    link.open = sw.open + se.open + nw.open + ne.open;
    coarse[(gid.y << (L.shiftY - 1u)) | gid.x] = link;
}

// ---------------------------------------------------------------------------
// 3. One Gauss-Seidel sweep over one colour of the checkerboard, in place.
//    Dispatched over half a row by the rows.
// ---------------------------------------------------------------------------
kernel void pressure_relax(
    device float* p [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const PressureLinks* links [[buffer(2)]],
    constant PressureLevel& L [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint x = (gid.x << 1) | ((gid.y + L.colour) & 1u);
    if (x > L.maskX || gid.y > L.maskY) return;
    const PressureRow row = pr_row(p, links, x, gid.y, L);
    if (row.diagonal > 0.0f) p[(gid.y << L.shiftY) | x] = (row.flux - b[(gid.y << L.shiftY) | x]) / row.diagonal;
}

// ---------------------------------------------------------------------------
// 4. Down: the residual, summed over each coarse cell's children, becomes the
//    coarse right-hand side, and the coarse pressure starts from zero. Only
//    the children of colour L.colour are read: the sweep just before this
//    relaxed the other colour, whose residual is therefore zero.
// ---------------------------------------------------------------------------
kernel void pressure_restrict(
    device const float* p [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const PressureLinks* links [[buffer(2)]],
    constant PressureLevel& L [[buffer(3)]],
    device float* coarseB [[buffer(4)]],
    device float* coarseP [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x > (L.maskX >> 1) || gid.y > (L.maskY >> 1)) return;
    float sum = 0.0f;
    for (uint c = 0; c < 2u; ++c) {
        const uint x = 2u * gid.x + c;
        const uint y = 2u * gid.y + (c ^ L.colour);
        const uint i = (y << L.shiftY) | x;
        const PressureRow row = pr_row(p, links, x, y, L);
        if (row.diagonal > 0.0f) sum += b[i] - (row.flux - row.diagonal * p[i]);
    }
    const uint coarse = (gid.y << (L.shiftY - 1u)) | gid.x;
    coarseB[coarse] = sum;
    coarseP[coarse] = 0.0f;
}

// ---------------------------------------------------------------------------
// 5. Up: add the coarse correction, interpolated bilinearly from the four
//    nearest coarse cells. A coarse cell with no equation holds no pressure
//    and is left out of the average.
// ---------------------------------------------------------------------------
kernel void pressure_prolong(
    device float* p [[buffer(0)]],
    device const PressureLinks* links [[buffer(2)]],
    constant PressureLevel& L [[buffer(3)]],
    device const float* coarseP [[buffer(4)]],
    device const PressureLinks* coarseLinks [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x > L.maskX || gid.y > L.maskY) return;
    const uint i = (gid.y << L.shiftY) | gid.x;
    const PressureLinks own = links[i];
    if (!any(own.faces != uchar4(0)) && own.open == 0.0f) return;
    const uint maskX = L.maskX >> 1, maskY = L.maskY >> 1, shiftY = L.shiftY - 1u;
    const uint x0 = gid.x >> 1, y0 = gid.y >> 1;
    const uint x1 = (x0 + ((gid.x & 1u) ? 1u : maskX)) & maskX;
    const uint y1 = (y0 + ((gid.y & 1u) ? 1u : maskY)) & maskY;
    const uint cells[4] = { (y0 << shiftY) | x0, (y0 << shiftY) | x1, (y1 << shiftY) | x0, (y1 << shiftY) | x1 };
    const float weights[4] = { 9.0f, 3.0f, 3.0f, 1.0f };
    float sum = 0.0f, total = 0.0f;
    for (uint c = 0; c < 4u; ++c) {
        const PressureLinks link = coarseLinks[cells[c]];
        if (!any(link.faces != uchar4(0)) && link.open == 0.0f) continue;
        total += weights[c];
        sum += weights[c] * coarseP[cells[c]];
    }
    if (total > 0.0f) p[i] += sum / total;
}

// ---------------------------------------------------------------------------
// 6. The coarsest level, solved in one dispatch: one threadgroup with a
//    thread per pair of cells, one of each colour, runs every sweep.
// ---------------------------------------------------------------------------
kernel void pressure_coarsest(
    device float* p [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const PressureLinks* links [[buffer(2)]],
    constant PressureLevel& L [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint y = tid >> (L.shiftY - 1u);
    const uint pair = tid & (L.maskX >> 1);
    for (uint sweep = 0; sweep < L.sweeps; ++sweep) {
        for (uint colour = 0; colour < 2u; ++colour) {
            const uint x = (pair << 1) | ((y + colour) & 1u);
            const uint i = (y << L.shiftY) | x;
            if (y <= L.maskY) {
                const PressureRow row = pr_row(p, links, x, y, L);
                if (row.diagonal > 0.0f) p[i] = mix(p[i], (row.flux - b[i]) / row.diagonal, L.omega);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. The largest residual |b - A p| in each block of 256 cells.
// ---------------------------------------------------------------------------
kernel void pressure_residual(
    device const float* p [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const PressureLinks* links [[buffer(2)]],
    constant PressureLevel& L [[buffer(3)]],
    device float* partialOut [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float sWorst[256];
    const uint x = gid & L.maskX;
    const uint y = gid >> L.shiftY;
    float residual = 0.0f;
    if (y <= L.maskY) {
        const PressureRow row = pr_row(p, links, x, y, L);
        if (row.diagonal > 0.0f) residual = fabs(b[gid] - (row.flux - row.diagonal * p[gid]));
    }
    sWorst[tid] = residual;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sWorst[tid] = max(sWorst[tid], sWorst[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) partialOut[tgId] = sWorst[0];
}
