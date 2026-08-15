//
//  LPBinning.metal
//  Sorting the wires into screen tiles. Runs on a resize and not otherwise.
//
//  ── The loop is inverted, and that is the whole point ─────────────────────
//
//  The usual shape of this is one thread per primitive, each atomically
//  appending itself to every tile it touches. That is what you write when the
//  primitives move, because then the bins have to be rebuilt every frame and the
//  scatter is the only way to do it in one pass.
//
//  Nothing here moves. So it is one thread per TILE instead, each looping over
//  the spans in index order and keeping the ones that reach it. Three things fall
//  out at once, and together they are most of the reason this project has no
//  per-frame sort:
//
//    * no atomics, because a tile owns its own bin;
//    * no clear pass, because a tile writes its own count;
//    * bins that are SORTED BY CONSTRUCTION, because the loop visits spans in
//      order. Float addition is not associative, so a bin whose order varied
//      between runs would give a pixel a different last bit — which is exactly
//      the class of bug that makes two renders of the same moment differ.
//
//  The test is the exact capsule rather than the span's bounding box. For a
//  45-degree segment the box is about five times the area of the capsule, which
//  is the worst case a diagonal primitive has, and taking it would put every span
//  in five times as many bins for nothing.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

namespace TileCoverage {

    /// The cheap half: does the span's bounding box, grown by `radius`, reach the
    /// tile at all. Geometry only, so it costs no attribute load.
    inline bool boxTouchesTile(float2 start, float2 end, float radius,
                               float2 tileMinimum, float2 tileMaximum) {
        float2 lowest = min(start, end) - radius;
        float2 highest = max(start, end) + radius;
        if (highest.x < tileMinimum.x || lowest.x > tileMaximum.x) { return false; }
        if (highest.y < tileMinimum.y || lowest.y > tileMaximum.y) { return false; }
        return true;
    }

    /// Separating-axis test between a capsule and an axis-aligned tile.
    ///
    /// Four axes: the two the tile has, and the two the segment has. That is
    /// exact for a rectangle swept along the segment, and very slightly
    /// permissive for a capsule — it accepts a few cases where only the square
    /// corner of the swept box would have reached the tile and the rounded cap
    /// does not. Permissive is the safe direction: the cost is an occasional
    /// extra entry in a bin sized with room to spare, where the other direction
    /// would drop a wire from a tile it crosses.
    inline bool capsuleTouchesTile(float2 start, float2 end, float radius,
                                   float2 tileMinimum, float2 tileMaximum) {
        if (!boxTouchesTile(start, end, radius, tileMinimum, tileMaximum)) {
            return false;
        }

        float2 centre = 0.5 * (tileMinimum + tileMaximum);
        float2 halfExtent = 0.5 * (tileMaximum - tileMinimum);

        float2 span = end - start;
        float length = metal::length(span);
        if (length < 1e-4) { return true; }
        float2 direction = span / length;
        float2 normal = float2(-direction.y, direction.x);

        float acrossDistance = abs(dot(normal, centre - start));
        float acrossExtent = abs(normal.x) * halfExtent.x + abs(normal.y) * halfExtent.y;
        if (acrossDistance > acrossExtent + radius) { return false; }

        float alongDistance = dot(direction, centre - start);
        float alongExtent = abs(direction.x) * halfExtent.x
                          + abs(direction.y) * halfExtent.y;
        if (alongDistance + alongExtent < -radius) { return false; }
        if (alongDistance - alongExtent > length + radius) { return false; }
        return true;
    }

    inline bool circleTouchesTile(float2 centre, float radius,
                                  float2 tileMinimum, float2 tileMaximum) {
        float2 closest = clamp(centre, tileMinimum, tileMaximum);
        float2 offset = centre - closest;
        return dot(offset, offset) <= radius * radius;
    }

    inline void tileBounds(uint tile, uint tileColumns,
                           thread float2 &minimum, thread float2 &maximum) {
        float width = float(LP_TILE_WIDTH);
        float2 corner = float2(float(tile % tileColumns), float(tile / tileColumns)) * width;
        minimum = corner;
        maximum = corner + width;
    }
}


/// One thread per tile: which spans reach into it.
kernel void kernel_bin_spans(device const float4 *spanGeometry [[buffer(LPBufferSpanGeometry)]],
                             device const LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                             device const uint *counters [[buffer(LPBufferCounters)]],
                             device uint *bins [[buffer(LPBufferSpanBins)]],
                             device uint *binCounts [[buffer(LPBufferSpanBinCounts)]],
                             constant LPBinningUniforms &uniforms [[buffer(LPBufferSettings)]],
                             uint tile [[thread_position_in_grid]]) {
    if (tile >= uniforms.tileCount) { return; }

    float2 tileMinimum, tileMaximum;
    TileCoverage::tileBounds(tile, uniforms.tileColumns, tileMinimum, tileMaximum);

    uint spanCount = counters[LPCounterSpanCount];
    uint binBase = tile * uint(LP_SPAN_BIN_CAPACITY);
    uint kept = 0u;

    for (uint spanIndex = 0u; spanIndex < spanCount; ++spanIndex) {
        float4 geometry = spanGeometry[spanIndex];

        // ── Two tests, and the split is the point ────────────────────────
        // The support radius is per LAYER, so the exact test needs an attribute
        // load — and the attributes are twice the size of the geometry. So the
        // cheap box test runs first at the COARSEST layer's radius, which is
        // conservative for every layer, and only a span that survives it pays to
        // find out how wide it really is. At three layers most of what the finest
        // one would have over-binned is rejected here for the price of four
        // compares.
        if (!TileCoverage::boxTouchesTile(geometry.xy, geometry.zw,
                                          uniforms.spanSupportRadiusPixels,
                                          tileMinimum, tileMaximum)) {
            continue;
        }
        float radius = uniforms.spanSupportRadiusPixels
                     * spanAttributes[spanIndex].pitchScale;
        if (!TileCoverage::capsuleTouchesTile(geometry.xy, geometry.zw, radius,
                                              tileMinimum, tileMaximum)) {
            continue;
        }
        if (kept < uint(LP_SPAN_BIN_CAPACITY)) {
            bins[binBase + kept] = spanIndex;
            kept += 1u;
        }
    }

    binCounts[tile] = kept;
}

/// One thread per tile: which corner flares reach into it.
///
/// A separate bin array from the spans, because a flare's radius is fifteen times
/// a wire's and it therefore touches an order of magnitude more tiles. Sharing
/// one array would mean sizing the span bin for the corner's occupancy and paying
/// that on every tile in the frame.
kernel void kernel_bin_corners(device const float4 *corners [[buffer(LPBufferCorners)]],
                               device const uint *counters [[buffer(LPBufferCounters)]],
                               device uint *bins [[buffer(LPBufferCornerBins)]],
                               device uint *binCounts [[buffer(LPBufferCornerBinCounts)]],
                               constant LPBinningUniforms &uniforms [[buffer(LPBufferSettings)]],
                               uint tile [[thread_position_in_grid]]) {
    if (tile >= uniforms.tileCount) { return; }

    float2 tileMinimum, tileMaximum;
    TileCoverage::tileBounds(tile, uniforms.tileColumns, tileMinimum, tileMaximum);

    uint spanCount = counters[LPCounterSpanCount];
    uint binBase = tile * uint(LP_CORNER_BIN_CAPACITY);
    uint kept = 0u;

    for (uint spanIndex = 0u; spanIndex < spanCount; ++spanIndex) {
        float4 corner = corners[spanIndex];
        if (corner.w == 0.0) { continue; }
        // `corner.w` is the layer's pitch scale, so it is both the presence flag
        // and the radius multiplier.
        if (!TileCoverage::circleTouchesTile(corner.xy,
                                             uniforms.cornerSupportRadiusPixels * corner.w,
                                             tileMinimum, tileMaximum)) {
            continue;
        }
        if (kept < uint(LP_CORNER_BIN_CAPACITY)) {
            bins[binBase + kept] = spanIndex;
            kept += 1u;
        }
    }

    binCounts[tile] = kept;
}
