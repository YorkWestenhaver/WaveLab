#include <metal_stdlib>
using namespace metal;

// A uniform grid of cells over a box, for finding the points near a point.
//
// The index is a counting sort, rebuilt from scratch in O(points + cells):
//
//   1. the client's kernel calls `cell_count` once per point;
//   2. `cell_scan_*` turn the counts into the start of each cell's run;
//   3. the client's kernel calls `cell_claim` once per point and moves the
//      point's data to the slot it returns.
//
// The points are then stored cell by cell, x fastest, so the cells around a
// point are a few contiguous runs of memory: one per row of cells, walked
// with CELL_FOR_NEIGHBOURS. A client's kernel file is compiled after this one.

#define CELL_BLOCK_LOG2 8u
#define CELL_BLOCK (1u << CELL_BLOCK_LOG2)

// Matches CellGridUniforms in CellIndex.swift.
struct CellGrid {
    float4 origin;      // xyz: the box's lowest corner; w: cells per unit length
    uint4 dims;         // cells along x, y and z; w: their product
};

static inline int3 cell_coord(float3 p, constant CellGrid& G) {
    return clamp(int3(floor((p - G.origin.xyz) * G.origin.w)), int3(0), int3(G.dims.xyz) - 1);
}

// Counts the point at `p` and returns its cell, which the client keeps for `cell_claim`.
static inline uint cell_count(float3 p, device atomic_uint* counts, constant CellGrid& G) {
    const int3 c = cell_coord(p, G);
    const uint cell = (uint(c.z) * G.dims.y + uint(c.y)) * G.dims.x + uint(c.x);
    atomic_fetch_add_explicit(&counts[cell], 1u, memory_order_relaxed);
    return cell;
}

// The slot of one point of `cell` in the sorted order. Each call takes one
// count back, so the counts are zero again once every point has claimed.
static inline uint cell_claim(uint cell, device atomic_uint* counts, device const uint* starts) {
    return starts[cell] + atomic_fetch_sub_explicit(&counts[cell], 1u, memory_order_relaxed) - 1u;
}

// The run [x, y) of sorted points in the three cells around `c` in the row
// of cells `dy` and `dz` away. Empty when that row is outside the grid.
static inline uint2 cell_row(int3 c, int dy, int dz, device const uint* starts, constant CellGrid& G) {
    const int y = c.y + dy;
    const int z = c.z + dz;
    if (y < 0 || y >= int(G.dims.y) || z < 0 || z >= int(G.dims.z)) return uint2(0u);
    const uint row = (uint(z) * G.dims.y + uint(y)) * G.dims.x;
    return uint2(starts[row + uint(max(c.x - 1, 0))], starts[row + uint(min(c.x + 1, int(G.dims.x) - 1)) + 1u]);
}

// Visits the index `j` of every sorted point in the cells around `p`: nine
// cells on a grid one cell deep, twenty-seven otherwise. A cell at least as
// wide as the search radius makes that every point within the radius.
#define CELL_FOR_NEIGHBOURS(j, p, starts, G) \
    { \
        const int3 cellCentre = cell_coord(p, G); \
        const int cellDepth = (G.dims.z > 1u) ? 1 : 0; \
        for (int cellDz = -cellDepth; cellDz <= cellDepth; ++cellDz) { \
            for (int cellDy = -1; cellDy <= 1; ++cellDy) { \
                const uint2 cellRun = cell_row(cellCentre, cellDy, cellDz, starts, G); \
                for (uint j = cellRun.x; j < cellRun.y; ++j) {
#define CELL_END_NEIGHBOURS }}}}

// ---------------------------------------------------------------------------
// Counts to starts: an exclusive prefix sum in three passes. Within a
// threadgroup the sum is a parallel scan: after the round with offset 2^r,
// every entry holds the sum of itself and the 2^(r+1) - 1 entries before it.
// ---------------------------------------------------------------------------

// One threadgroup of CELL_BLOCK threads per block of cells: each cell's start
// within its block, and the block's total.
kernel void cell_scan_blocks(
    device const atomic_uint* counts [[buffer(0)]],
    device uint* starts [[buffer(1)]],
    device uint* blocks [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    uint cell [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint block [[threadgroup_position_in_grid]]
) {
    threadgroup uint sums[CELL_BLOCK];
    threadgroup uint next[CELL_BLOCK];

    const uint count = (cell < G.dims.w) ? atomic_load_explicit(&counts[cell], memory_order_relaxed) : 0u;
    sums[tid] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1u; offset < CELL_BLOCK; offset <<= 1) {
        next[tid] = sums[tid] + ((tid >= offset) ? sums[tid - offset] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] = next[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (cell < G.dims.w) starts[cell] = sums[tid] - count;
    if (tid == CELL_BLOCK - 1u) blocks[block] = sums[tid];
}

// One threadgroup of CELL_TOP threads: each block's start, and the total
// after the last cell. A thread takes a run of consecutive blocks, long
// enough that the threads cover them all.
#define CELL_TOP 1024u

kernel void cell_scan_top(
    device uint* starts [[buffer(1)]],
    device uint* blocks [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint sums[CELL_TOP];
    threadgroup uint next[CELL_TOP];

    const uint blockCount = (G.dims.w + CELL_BLOCK - 1u) >> CELL_BLOCK_LOG2;
    const uint run = (blockCount + CELL_TOP - 1u) / CELL_TOP;
    const uint first = min(tid * run, blockCount);
    const uint end = min(first + run, blockCount);
    uint total = 0u;
    for (uint block = first; block < end; ++block) total += blocks[block];
    sums[tid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1u; offset < CELL_TOP; offset <<= 1) {
        next[tid] = sums[tid] + ((tid >= offset) ? sums[tid - offset] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] = next[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sum = sums[tid] - total;
    for (uint block = first; block < end; ++block) {
        const uint size = blocks[block];
        blocks[block] = sum;
        sum += size;
    }
    if (tid == CELL_TOP - 1u) starts[G.dims.w] = sums[tid];
}

// One thread per cell: its start among all the points.
kernel void cell_scan_finish(
    device uint* starts [[buffer(1)]],
    device const uint* blocks [[buffer(2)]],
    constant CellGrid& G [[buffer(3)]],
    uint cell [[thread_position_in_grid]]
) {
    if (cell >= G.dims.w) return;
    starts[cell] += blocks[cell >> CELL_BLOCK_LOG2];
}
