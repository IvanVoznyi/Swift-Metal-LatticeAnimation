//
//  LPLattice.metal
//  Building the maze. Everything in this file runs on a reseed and not otherwise
//  — a resize re-runs it too, because the pitch changes with the drawable, but
//  nothing here is touched by a frame.
//
//  The whole build is FIVE dispatches with no atomic in any of them. That is not
//  a flourish; it is the reason the same seed reproduces. An atomic append hands
//  out indices in whatever order the threads happen to finish, and the pulse on a
//  path is a hash of that path's INDEX, so a build that numbered its paths
//  differently from one run to the next would put different light on the same
//  wires. The two prefix scans below are what buy determinism, and they cost
//  about a fifth of a millisecond.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

/// An edge is DRAWN only if the vertices at both of its ends selected it.
///
/// Each vertex keeps at most two of its incident half-edges, but it makes that
/// choice alone — so one end can keep an edge the other drops. Requiring both is
/// what makes "at most two wires meet at any point" a property of the picture
/// rather than of one vertex's opinion, and it is the entire crossing fix.
inline bool edgeIsDrawn(device const uint *halfEdgeKept, uint cell) {
    return halfEdgeKept[cell * 2u] != 0u && halfEdgeKept[cell * 2u + 1u] != 0u;
}

/// The next half-edge on a walk, or NONE when the wire stops here — either
/// because the vertex paired nothing onto it, or because what it paired onto was
/// dropped by the vertex at that edge's far end.
inline uint drawnSuccessor(device const uint *halfEdgeNext,
                           device const uint *halfEdgeKept, uint directed) {
    uint next = halfEdgeNext[directed];
    if (next == LP_HALF_EDGE_NONE) { return LP_HALF_EDGE_NONE; }
    return edgeIsDrawn(halfEdgeKept, next >> 1u) ? next : LP_HALF_EDGE_NONE;
}

// ─── 1. The cells ─────────────────────────────────────────────────────────

/// One thread per cell: which way this cell's diagonal leans, if it has one.
///
/// Dispatched at CAPACITY rather than at the live cell count, so that a grid
/// which just shrank leaves no stale state behind it — the tail is written as
/// empty rather than left as whatever the larger grid put there.
kernel void kernel_seed_lattice(device uint *cellStates [[buffer(LPBufferCellStates)]],
                                device uint *halfEdgeNext [[buffer(LPBufferHalfEdgeNext)]],
                                device uint *halfEdgeKept [[buffer(LPBufferHalfEdgeKept)]],
                                device uint *cellOccupied [[buffer(LPBufferCellOccupied)]],
                                constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                                uint slot [[thread_position_in_grid]]) {
    // One dispatch covers every layer; the thread index carries which.
    uint layer = slot / uniforms.cellsPerLayer;
    uint cell = slot - layer * uniforms.cellsPerLayer;
    if (layer >= uniforms.layerCount) { return; }
    LPLayerGeometry geometry = uniforms.layers[layer];

    // Both half-edges start as dead ends. `kernel_pair_vertices` only ever writes
    // the ones whose arrival vertex is inside the grid, so the wires that run off
    // the edge of the frame are left terminated here and nowhere else.
    uint halfEdgeBase = layer * uniforms.halfEdgesPerLayer;
    halfEdgeNext[halfEdgeBase + cell * 2u + 0u] = LP_HALF_EDGE_NONE;
    halfEdgeNext[halfEdgeBase + cell * 2u + 1u] = LP_HALF_EDGE_NONE;
    // An edge whose vertex never ran — off the grid — is kept by default, so a
    // wire that leaves the frame is not clipped at the last vertex inside it.
    halfEdgeKept[halfEdgeBase + cell * 2u + 0u] = 1u;
    halfEdgeKept[halfEdgeBase + cell * 2u + 1u] = 1u;
    cellOccupied[halfEdgeBase + cell * 2u + 0u] = 0u;
    cellOccupied[halfEdgeBase + cell * 2u + 1u] = 0u;

    if (cell >= geometry.cellCount) {
        cellStates[slot] = LPCellEmpty;
        return;
    }
    uint column = cell % geometry.latticeColumns;
    uint row = cell / geometry.latticeColumns;
    // Every cell holds a wire. The grid is complete — see `cellState`.
    cellStates[slot] = LatticeTopology::cellState(column, row);
    cellOccupied[halfEdgeBase + cell * 2u] = 1u;
}

// ─── 5. Placing every candidate wire ──────────────────────────────────────

/// One thread per cell: write the geometry of every OCCUPIED cell's wire, drawn
/// or not, at the index the occupancy scan gave it.
///
/// Separate from the walk, and that separation is the point. The walk only visits
/// wires that survived the degree-2 rule, but the tile bins have to cover every
/// candidate — otherwise a wire that comes back when the keep cycle turns would
/// have no bin to be found in. Geometry and bins therefore describe the CANDIDATE
/// set, which is a pure function of the seed and the drawable, and the drawn set
/// varies underneath them without either being rebuilt.
kernel void kernel_place_spans(device const uint *cellStates [[buffer(LPBufferCellStates)]],
                               device const uint *cellOccupied [[buffer(LPBufferCellOccupied)]],
                               device const uint *spanScan [[buffer(LPBufferPathSpanScan)]],
                               device float4 *spanGeometry [[buffer(LPBufferSpanGeometry)]],
                               device LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                               device float4 *corners [[buffer(LPBufferCorners)]],
                               constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                               uint slot [[thread_position_in_grid]]) {
    uint layer = slot / uniforms.cellsPerLayer;
    uint cell = slot - layer * uniforms.cellsPerLayer;
    if (layer >= uniforms.layerCount) { return; }
    LPLayerGeometry geometry = uniforms.layers[layer];

    uint halfEdge = layer * uniforms.halfEdgesPerLayer + cell * 2u;
    if (cell >= geometry.cellCount || cellOccupied[halfEdge] == 0u) { return; }

    uint spanIndex = spanScan[halfEdge];
    uint state = cellStates[slot];
    uint column = cell % geometry.latticeColumns;
    uint row = cell / geometry.latticeColumns;

    float2 origin = float2(geometry.latticeOriginXPixels, geometry.latticeOriginYPixels);
    uint2 fromVertex = LatticeTopology::endpointVertex(state, column, row, 0u);
    uint2 toVertex = LatticeTopology::endpointVertex(state, column, row, 1u);
    float2 fromPixel = origin + float2(fromVertex) * geometry.cellPitchPixels;
    float2 toPixel = origin + float2(toVertex) * geometry.cellPitchPixels;

    // ── Stop short of both vertices ──────────────────────────────────────
    // This cell's side is drawn as ITS side, not as part of a line running
    // through the grid. See the note on `LP_SEGMENT_GAP_PITCH`: without the gap
    // the two collinear neighbours either side of a vertex join into one straight
    // line, two such lines meet at every vertex, and the grid is a field of X's.
    float2 direction = normalize(toPixel - fromPixel);
    float gap = LP_SEGMENT_GAP_PITCH * geometry.cellPitchPixels;
    spanGeometry[spanIndex] = float4(fromPixel + direction * gap,
                                     toPixel - direction * gap);
    corners[spanIndex] = float4(0.0);

    // Undrawn by default: `pathLengthPixels` of zero is what the illumination
    // kernel reads as "no particle can be on this", so a candidate the pairing
    // dropped costs a bin entry and nothing else. The walk overwrites this for
    // every wire that survived.
    LPSpanAttributes attributes;
    attributes.pathIndex = 0u;
    attributes.stepIndex = 0u;
    attributes.arcStartPixels = 0.0;
    attributes.pathLengthPixels = 0.0;
    attributes.pitchScale = geometry.pitchScale;
    attributes.radianceScale = geometry.radianceScale;
    attributes.speedScale = geometry.speedScale;
    attributes.keepPeriodSeconds = geometry.keepPeriodSeconds;
    spanAttributes[spanIndex] = attributes;
}

// ─── 2. The junctions ─────────────────────────────────────────────────────

/// One thread per vertex: decide what continues into what.
///
/// Every directed half-edge is written by exactly ONE thread — the vertex it
/// arrives at — so there is no race here and no need for one to be excluded.
/// That is the whole reason the successor table is built vertex-first instead of
/// being discovered by the walk: a walk that decided its own continuations would
/// have two walkers deciding the same junction, and whichever wrote last would
/// win.
kernel void kernel_pair_vertices(device const uint *cellStates [[buffer(LPBufferCellStates)]],
                                 device uint *halfEdgeNext [[buffer(LPBufferHalfEdgeNext)]],
                                 device uint *halfEdgeKept [[buffer(LPBufferHalfEdgeKept)]],
                                 constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                                 uint slot [[thread_position_in_grid]]) {
    uint layer = slot / uniforms.verticesPerLayer;
    uint vertexIndex = slot - layer * uniforms.verticesPerLayer;
    if (layer >= uniforms.layerCount) { return; }
    LPLayerGeometry geometry = uniforms.layers[layer];
    if (vertexIndex >= geometry.vertexColumns * geometry.vertexRows) { return; }

    uint cellBase = layer * uniforms.cellsPerLayer;
    uint halfEdgeBase = layer * uniforms.halfEdgesPerLayer;
    uint2 node = uint2(vertexIndex % geometry.vertexColumns,
                       vertexIndex / geometry.vertexColumns);

    // Which of the four slots actually has a wire in it.
    uint presentMask = 0u;
    uint slotCellIndex[4];
    uint slotEndpoint[4];
    for (uint corner = 0u; corner < 4u; ++corner) {
        uint column, row, wanted, endpoint;
        if (!LatticeTopology::slotCell(corner, node, geometry.latticeColumns,
                                       geometry.latticeRows,
                                       column, row, wanted, endpoint)) {
            continue;
        }
        uint cell = LatticeTopology::cellIndex(column, row, geometry.latticeColumns);
        if (cellStates[cellBase + cell] != wanted) { continue; }
        slotCellIndex[corner] = cell;
        slotEndpoint[corner] = endpoint;
        presentMask |= (1u << corner);
    }
    if (presentMask == 0u) { return; }

    uint pairing = LatticeTopology::pairing(geometry.seed, node, presentMask,
                                            uniforms.straightRunBias);
    uint selected = LatticeTopology::selectedMask(pairing);

    // ── The keep mask, and why it takes two vertices to draw an edge ──────
    // This vertex selects at most two of its incident half-edges. But an edge has
    // TWO ends, and the vertex at the other end made its own choice — so an edge
    // this one keeps may still be dropped over there. Writing the selection out
    // per half-edge and requiring BOTH ends to have selected it is what makes
    // "at most two wires meet at any point" true of the DRAWN picture rather than
    // just of one vertex's opinion. Leaving a half-edge unpaired without this
    // would leave the crossing on screen as two paths that happen to end at a
    // point, which is the whole bug this replaces.
    for (uint corner = 0u; corner < 4u; ++corner) {
        if ((presentMask & (1u << corner)) == 0u) { continue; }
        uint arriving = LatticeTopology::halfEdge(slotCellIndex[corner],
                                                  slotEndpoint[corner]);
        halfEdgeKept[halfEdgeBase + arriving] = (selected & (1u << corner)) != 0u ? 1u : 0u;
    }

    for (uint corner = 0u; corner < 4u; ++corner) {
        if ((presentMask & (1u << corner)) == 0u) { continue; }
        uint partner = LatticeTopology::partnerSlot(pairing, corner);
        if (partner > 3u) { continue; }

        // Arriving here along `slot`, leaving along `partner`. The partner's
        // endpoint is the one AT this vertex, so the half-edge that leaves is the
        // one arriving at its other end.
        uint arriving = LatticeTopology::halfEdge(slotCellIndex[corner], slotEndpoint[corner]);
        uint leaving = LatticeTopology::halfEdge(slotCellIndex[partner],
                                                 1u - slotEndpoint[partner]);
        halfEdgeNext[halfEdgeBase + arriving] = halfEdgeBase + leaving;
    }
}

// ─── 3. Which half-edges start a path ─────────────────────────────────────

/// One thread per directed half-edge: does a path start here, and how long is it.
///
/// The pairing is a perfect matching, so every half-edge has exactly one
/// successor and one predecessor, and a walk is therefore a simple path or a
/// simple cycle. Both cases need a CANONICAL end to start from, because an open
/// chain has two of them and a cycle has none:
///
///   * an open chain is claimed by whichever of its two terminal half-edges has
///     the lower index;
///   * a cycle is claimed by the half-edge `2 * m`, where `m` is the lowest cell
///     index it visits. Exactly one thread can satisfy that, whichever way round
///     the cycle it happens to be walking.
///
/// Both rules are pure functions of the topology, which is what makes the path
/// numbering the same on every run and on every device.
kernel void kernel_mark_path_starts(device const uint *cellStates [[buffer(LPBufferCellStates)]],
                                    device const uint *halfEdgeNext [[buffer(LPBufferHalfEdgeNext)]],
                                    device const uint *halfEdgeKept [[buffer(LPBufferHalfEdgeKept)]],
                                    device uint *startFlags [[buffer(LPBufferPathStartFlags)]],
                                    device uint *startLengths [[buffer(LPBufferPathStartLengths)]],
                                    constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                                    uint directed [[thread_position_in_grid]]) {
    startFlags[directed] = 0u;
    startLengths[directed] = 0u;

    uint layer = directed / uniforms.halfEdgesPerLayer;
    if (layer >= uniforms.layerCount) { return; }
    uint local = directed - layer * uniforms.halfEdgesPerLayer;
    if (local >= uniforms.layers[layer].halfEdgeCount) { return; }

    // `halfEdgesPerLayer` is twice `cellsPerLayer`, so `directed >> 1` is already
    // the GLOBAL cell index and everything below — the walk, the cycle rule, the
    // cell lookup — works across layers without knowing they exist. A cycle
    // cannot cross layers, so the canonical-minimum rule is still per-cycle.
    if (cellStates[directed >> 1u] == LPCellEmpty) { return; }
    // An edge one of whose ends dropped it is not in the picture, so it starts
    // nothing and belongs to no path.
    if (!edgeIsDrawn(halfEdgeKept, directed >> 1u)) { return; }

    // `next[reversed(d)]` is the reverse of d's predecessor, so this is NONE
    // exactly when nothing runs into d. One table lookup answers a question that
    // would otherwise need a backwards walk.
    uint predecessor = drawnSuccessor(halfEdgeNext, halfEdgeKept,
                                      LatticeTopology::halfEdgeReversed(directed));

    uint walk = directed;
    uint length = 0u;
    uint minimumCell = directed >> 1u;
    bool closed = false;
    for (uint step = 0u; step < LP_PATH_MAX_SPANS; ++step) {
        length += 1u;
        minimumCell = min(minimumCell, walk >> 1u);
        uint next = drawnSuccessor(halfEdgeNext, halfEdgeKept, walk);
        if (next == LP_HALF_EDGE_NONE) { break; }
        if (next == directed) { closed = true; break; }
        walk = next;
    }

    if (predecessor == LP_HALF_EDGE_NONE) {
        uint otherEnd = LatticeTopology::halfEdgeReversed(walk);
        if (directed > otherEnd) { return; }
    } else if (closed) {
        if (directed != minimumCell * 2u) { return; }
    } else {
        // Somewhere in the middle of an open chain.
        return;
    }

    startFlags[directed] = 1u;
    startLengths[directed] = length;
}

// ─── 4. Numbering them ────────────────────────────────────────────────────

constant uint kScanThreadsPerGroup = 256u;
/// 256 threads over the narrowest simdgroup any Metal device reports is 8, but
/// the array is sized for the widest legal threadgroup so that a device with a
/// simdgroup of 8 — none exists, and one might — cannot walk off the end.
constant uint kMaxSimdGroups = 32u;

/// ONE threadgroup, scanning the whole half-edge array in chunks.
///
/// Two exclusive prefix sums at once, and they answer different questions.
///
/// The first is over the START FLAGS and turns a start into a path index.
///
/// The second is over CELL OCCUPANCY and turns a cell into a span index. That
/// choice is load-bearing: occupancy is a hash of the seed and the cell and does
/// not depend on the pairing, so a span keeps its index when the pairing changes
/// — which is what lets the geometry and the tile bins be built ONCE and never
/// rebuilt while the drawn set turns over underneath them. Numbering spans in
/// walk order instead, which is what this used to do, made every span index a
/// function of the pairing and every tile bin garbage the moment it moved.
///
/// `simd_prefix_inclusive_sum` does within a simdgroup what the textbook Blelloch
/// scan does in threadgroup memory with five barriers, in one instruction. What
/// is left is stitching the simdgroup totals together, which is the small serial
/// loop below — at eight simdgroups it is eight adds, and a second scan to avoid
/// them would cost more than they do.
///
/// A single group rather than a two-level scan across many because there are at
/// most 8192 entries here. The kernel launches once per reseed, runs in tens of
/// microseconds, and a multi-group scan would need a second dispatch and an
/// intermediate buffer to save none of them.
kernel void kernel_scan_path_starts(device const uint *startFlags [[buffer(LPBufferPathStartFlags)]],
                                    device const uint *cellOccupied [[buffer(LPBufferCellOccupied)]],
                                    device uint *startScan [[buffer(LPBufferPathStartScan)]],
                                    device uint *spanScan [[buffer(LPBufferPathSpanScan)]],
                                    device uint *counters [[buffer(LPBufferCounters)]],
                                    constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                                    uint threadIndex [[thread_position_in_threadgroup]],
                                    uint laneIndex [[thread_index_in_simdgroup]],
                                    uint laneCount [[threads_per_simdgroup]],
                                    uint simdIndex [[simdgroup_index_in_threadgroup]],
                                    uint simdCount [[simdgroups_per_threadgroup]]) {
    threadgroup uint2 simdTotals[kMaxSimdGroups];

    // The whole array, gaps and all, so the indices it hands out are dense
    // and unique ACROSS layers. That is what lets layers stop existing as an
    // index space the moment this kernel finishes.
    uint count = uniforms.layerCount * uniforms.halfEdgesPerLayer;
    uint2 carry = uint2(0u);

    for (uint base = 0u; base < count; base += kScanThreadsPerGroup) {
        uint index = base + threadIndex;
        // Occupancy lives on the EVEN half-edge of each cell, because
        // `halfEdgesPerLayer` is twice `cellsPerLayer` and that makes one scan
        // serve both streams without a second array length to reason about.
        uint2 value = index < count ? uint2(startFlags[index], cellOccupied[index])
                                    : uint2(0u);

        uint2 inclusive = uint2(simd_prefix_inclusive_sum(value.x),
                                simd_prefix_inclusive_sum(value.y));
        if (laneIndex == laneCount - 1u) { simdTotals[simdIndex] = inclusive; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint2 precedingSimds = uint2(0u);
        for (uint s = 0u; s < simdIndex; ++s) { precedingSimds += simdTotals[s]; }
        uint2 chunkTotal = uint2(0u);
        for (uint s = 0u; s < simdCount; ++s) { chunkTotal += simdTotals[s]; }

        if (index < count) {
            uint2 exclusive = carry + precedingSimds + inclusive - value;
            startScan[index] = exclusive.x;
            spanScan[index] = exclusive.y;
        }

        // Every thread has finished reading `simdTotals` before the next lap
        // overwrites it. The barrier is uniform because the loop bound is, which
        // is why the `index < count` guard is around the WRITE and not around
        // anything above it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        carry += chunkTotal;
    }

    if (threadIndex == 0u) {
        counters[LPCounterPathCount] = carry.x;
        counters[LPCounterSpanCount] = carry.y;
    }
}

// ─── 5. Walking them out ──────────────────────────────────────────────────

/// One thread per path start: emit its spans, in order, at the offset the scan
/// gave it.
///
/// Every span index is `spanScan[start] + step`, which is a pure function of the
/// topology — so the same seed and the same drawable produce not just the same
/// picture but the same NUMBERING, which is what the determinism claim
/// actually checks.
kernel void kernel_walk_paths(device const uint *cellStates [[buffer(LPBufferCellStates)]],
                              device const uint *halfEdgeNext [[buffer(LPBufferHalfEdgeNext)]],
                              device const uint *startFlags [[buffer(LPBufferPathStartFlags)]],
                              device const uint *startLengths [[buffer(LPBufferPathStartLengths)]],
                              device const uint *halfEdgeKept [[buffer(LPBufferHalfEdgeKept)]],
                              device const uint *startScan [[buffer(LPBufferPathStartScan)]],
                              device const uint *spanScan [[buffer(LPBufferPathSpanScan)]],
                              device LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                              device float4 *corners [[buffer(LPBufferCorners)]],
                              device float *pathLengths [[buffer(LPBufferPathLengths)]],
                              constant LPLatticeUniforms &uniforms [[buffer(LPBufferSettings)]],
                              uint directed [[thread_position_in_grid]]) {
    if (directed >= uniforms.layerCount * uniforms.halfEdgesPerLayer) { return; }
    if (startFlags[directed] == 0u) { return; }

    uint layer = directed / uniforms.halfEdgesPerLayer;
    LPLayerGeometry geometry = uniforms.layers[layer];
    uint cellBase = layer * uniforms.cellsPerLayer;

    uint pathIndex = startScan[directed];
    uint spanCount = startLengths[directed];

    float spanLength = geometry.cellPitchPixels * M_SQRT2_F;
    float pathLength = float(spanCount) * spanLength;
    pathLengths[pathIndex] = pathLength;

    uint walk = directed;
    for (uint step = 0u; step < spanCount; ++step) {
        uint cell = walk >> 1u;
        uint layerBase = layer * uniforms.halfEdgesPerLayer;
        // Indexed by CELL through the occupancy scan, not by walk order. The
        // geometry at this index was written by `kernel_place_spans` and does not
        // move when the pairing changes — which is what keeps the tile bins valid.
        uint spanIndex = spanScan[layerBase + (cell - cellBase) * 2u];

        LPSpanAttributes attributes = spanAttributes[spanIndex];
        attributes.pathIndex = pathIndex;
        // The route ARRIVES at `walk & 1`, so it entered from the other end. A
        // detouring runner needs that to know whether its own walk runs with this
        // route's arc or against it — see the note on `stepIndex`.
        attributes.stepIndex = step
                             | ((1u - (walk & 1u)) << LP_STEP_ENTRY_ENDPOINT_SHIFT);
        attributes.arcStartPixels = float(step) * spanLength;
        attributes.pathLengthPixels = pathLength;
        spanAttributes[spanIndex] = attributes;

        uint next = drawnSuccessor(halfEdgeNext, halfEdgeKept, walk);
        if (next == LP_HALF_EDGE_NONE) { break; }

        // A junction is a corner when the two cells lean opposite ways; when they
        // lean the same way the path runs straight through and there is nothing
        // to flare.
        if (cellStates[next >> 1u] != cellStates[cell]) {
            uint endpoint = walk & 1u;
            uint localCell = cell - cellBase;
            uint2 toVertex = LatticeTopology::endpointVertex(cellStates[cell],
                                                             localCell % geometry.latticeColumns,
                                                             localCell / geometry.latticeColumns,
                                                             endpoint);
            float2 toPixel = float2(geometry.latticeOriginXPixels,
                                    geometry.latticeOriginYPixels)
                           + float2(toVertex) * geometry.cellPitchPixels;
            corners[spanIndex] = float4(toPixel,
                                        LP_CORNER_WEIGHT * geometry.pitchScale,
                                        geometry.pitchScale);
        }
        walk = next;
    }
}
