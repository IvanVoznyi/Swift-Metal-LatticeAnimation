//
//  LPRaster.metal
//  Turning the wires into pixels. The most expensive kernel in the project and
//  the only one whose cost is worth arguing about.
//
//  ── Why tiles at all, at only a few hundred spans ─────────────────────────
//
//  Brute force is 340 spans times 8.29 million pixels at 4K, which is 2.8 billion
//  segment-pixel tests a frame and 338 billion a second at 120 Hz. Even at a very
//  lean dozen operations per REJECTED span that is around four teraops of pure
//  rejection, against the two-and-a-half to three-and-a-half teraflops an M1, M2
//  or A17 has in total. It is not close.
//
//  Binned, average occupancy is a shade over one span per tile, so the same frame
//  is about eleven million profile evaluations — and, because the pitch scales
//  with the drawable, it is about eleven million at every resolution. A cost that
//  does not move is worth more here than a lower one that does.
//
//  ── Why not instanced quads with additive blending ────────────────────────
//
//  It would be cheaper still: one oriented quad per span is about one screen's
//  worth of fill. It is rejected for two reasons that have nothing to do with
//  speed. It needs a render encoder between the illumination compute and the
//  bloom compute, which breaks the single-encoder frame this renderer is built
//  around; and additive blending resolves in raster order, so two overlapping
//  quads sum in whichever order the hardware got to them. Float addition is not
//  associative, so that is a last-bit difference between two runs of the same
//  frame — and the picture claims to be reproducible.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

/// One threadgroup is 32 x 8 and a tile is 32 x 32, so four groups cover a tile
/// and each reads exactly one bin list.
///
/// Not 32 x 32. A kernel with several `exp` calls and two threadgroup arrays
/// reports a `maxTotalThreadsPerThreadgroup` below 1024 on real hardware from
/// register pressure alone, and `RasterPass.init` refuses to build rather than
/// discovering that as a dispatch failure — so asking for 1024 here would not be
/// a slow app, it would be no app.
kernel void kernel_render_tiles(device const uint *spanBins [[buffer(LPBufferSpanBins)]],
                                device const uint *spanBinCounts [[buffer(LPBufferSpanBinCounts)]],
                                device const uint *cornerBins [[buffer(LPBufferCornerBins)]],
                                device const uint *cornerBinCounts [[buffer(LPBufferCornerBinCounts)]],
                                device const float4 *spanGeometry [[buffer(LPBufferSpanGeometry)]],
                                device const LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                                device const float4 *corners [[buffer(LPBufferCorners)]],
                                device const float4 *illumination [[buffer(LPBufferIllumination)]],
                                texture2d<float, access::write> destination [[texture(LPTextureDestination)]],
                                constant LPRasterUniforms &uniforms [[buffer(LPBufferSettings)]],
                                uint2 groupPosition [[threadgroup_position_in_grid]],
                                uint2 localPosition [[thread_position_in_threadgroup]],
                                uint localIndex [[thread_index_in_threadgroup]]) {
    // Four groups stacked per tile, so the tile row is the group row over four.
    uint tileColumn = groupPosition.x;
    uint tileRow = groupPosition.y / uint(LP_TILE_WIDTH / LP_RASTER_THREADGROUP_HEIGHT);
    uint tile = tileRow * uniforms.tileColumns + tileColumn;
    bool tileInRange = tileColumn < uniforms.tileColumns && tileRow < uniforms.tileRows;

    threadgroup float4 sharedGeometry[LP_SPAN_BIN_CAPACITY];
    threadgroup uint sharedSpanIndex[LP_SPAN_BIN_CAPACITY];
    threadgroup float sharedPitchScale[LP_SPAN_BIN_CAPACITY];
    threadgroup float4 sharedCorner[LP_CORNER_BIN_CAPACITY];
    threadgroup uint sharedCornerIndex[LP_CORNER_BIN_CAPACITY];
    threadgroup uint sharedCounts[2];

    // ── The cooperative load ─────────────────────────────────────────────
    // Every pixel in the group reads every span in the bin, so the geometry is
    // pulled once into threadgroup memory instead of 256 times out of device
    // memory. The ATTRIBUTES are deliberately not pulled with it: a pixel only
    // wants those once it has proved to be inside the capsule, which most pixels
    // are not, and the ones that are share them with their neighbours through the
    // cache anyway.
    if (localIndex == 0u) {
        sharedCounts[0] = tileInRange ? spanBinCounts[tile] : 0u;
        sharedCounts[1] = tileInRange ? cornerBinCounts[tile] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint spanCount = sharedCounts[0];
    uint cornerCount = sharedCounts[1];

    if (localIndex < spanCount) {
        uint spanIndex = spanBins[tile * uint(LP_SPAN_BIN_CAPACITY) + localIndex];
        sharedSpanIndex[localIndex] = spanIndex;
        sharedGeometry[localIndex] = spanGeometry[spanIndex];
        // The one attribute every pixel needs for every span, so it is preloaded
        // with the geometry. The rest stay in device memory, read only once a
        // pixel has proved to be inside the capsule.
        sharedPitchScale[localIndex] = spanAttributes[spanIndex].pitchScale;
    }
    if (localIndex < cornerCount) {
        uint spanIndex = cornerBins[tile * uint(LP_CORNER_BIN_CAPACITY) + localIndex];
        sharedCornerIndex[localIndex] = spanIndex;
        sharedCorner[localIndex] = corners[spanIndex];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Past both barriers, and only now is it safe to leave ─────────────
    // A `threadgroup_barrier` has to be reached by every thread in the group, so
    // a thread that returned early because its pixel is off the edge of the frame
    // would hang the ones that did not. Both barriers are above; the bounds test
    // is here.
    uint2 pixelIndex = uint2(tileColumn * uint(LP_TILE_WIDTH) + localPosition.x,
                             groupPosition.y * uint(LP_RASTER_THREADGROUP_HEIGHT)
                                 + localPosition.y);
    if (pixelIndex.x >= uniforms.viewportWidthPixels
        || pixelIndex.y >= uniforms.viewportHeightPixels) {
        return;
    }

    float2 pixel = float2(pixelIndex) + 0.5;
    float2 centre = 0.5 * float2(float(uniforms.viewportWidthPixels),
                                 float(uniforms.viewportHeightPixels));
    // Normalised so the frame's corner is 1. The aberration grows with it, which
    // is what lateral aberration does.
    float radial = length(pixel - centre) / max(length(centre), 1.0);

    float supportSquared = uniforms.spanSupportRadiusPixels
                         * uniforms.spanSupportRadiusPixels;
    float cornerSupportSquared = uniforms.cornerSupportRadiusPixels
                               * uniforms.cornerSupportRadiusPixels;
    float sampleScale = float(max(uniforms.samplesPerSpan - 1u, 1u));

    // Accumulated in `float3`, not `half3`. The ghost maze is the darkest thing
    // in the frame and the most banding-prone, and ten bits of mantissa is not
    // enough to keep a sum of small numbers smooth down there. The RESULT is
    // stored as `rgba16Float`, where the value is no longer a running total.
    float3 accumulated = float3(0.0);

    for (uint i = 0u; i < spanCount; ++i) {
        float4 geometry = sharedGeometry[i];
        float along = LPNeon::closestParameter(pixel, geometry.xy, geometry.zw);
        float2 offset = pixel - mix(geometry.xy, geometry.zw, along);
        float distanceSquared = dot(offset, offset);
        if (distanceSquared > supportSquared) { continue; }

        uint spanIndex = sharedSpanIndex[i];
        // Every width in the profile scales with the span's layer, so the two
        // precomputed reciprocals — which are `1 / 2 sigma^2` — scale with the
        // INVERSE SQUARE of it.
        float pitchScale = max(sharedPitchScale[i], 1e-3);
        float inverseScaleSquared = 1.0 / (pitchScale * pitchScale);
        float inverseCore = uniforms.inverseTwoCoreSigmaSquared * inverseScaleSquared;
        float inverseHalo = uniforms.inverseTwoHaloSigmaSquared * inverseScaleSquared;
        float base = LPNeon::profile(distanceSquared, inverseCore, inverseHalo,
                                     LP_HALO_WEIGHT);
        float sampleCoordinate = along * sampleScale;
        uint lower = uint(sampleCoordinate);
        uint upper = min(lower + 1u, uniforms.samplesPerSpan - 1u);
        uint sampleBase = spanIndex * uniforms.samplesPerSpan;
        float3 radiance = mix(illumination[sampleBase + lower].rgb,
                              illumination[sampleBase + upper].rgb,
                              sampleCoordinate - float(lower));

        // ── Chromatic aberration, on the geometry ────────────────────────
        // Red focuses long, so the red image of the wire is MAGNIFIED: the same
        // profile value lands at a slightly larger distance. Blue is the mirror
        // of that. Expanding the profile to first order about `distance` costs
        // one multiply-add per channel where evaluating it twice more would cost
        // two more `exp` calls — and at eleven million evaluations a frame that
        // is the difference between the effect being free and being the most
        // expensive thing here. The derivative is the analytic one, and it agrees
        // with a finite
        // difference, because getting it wrong is invisible in review.
        float3 perChannel = float3(base);
        if (uniforms.aberrationStrength > 0.0) {
            float distance = sqrt(distanceSquared);
            float slope = LPNeon::profileDerivative(distance, distanceSquared,
                                                    inverseCore, inverseHalo,
                                                    LP_HALO_WEIGHT);
            float shift = distance * uniforms.aberrationStrength * radial * slope;
            perChannel = float3(base - shift, base, base + shift);
        }
        accumulated += radiance * perChannel;
    }

    // ── The corner flares ────────────────────────────────────────────────
    // In this kernel and not in the composite, because they have to land in the
    // HDR texture to feed the bloom prefilter. A flare added after the bloom is a
    // bright disc that does not glow, which is the one thing a flare is for.
    for (uint i = 0u; i < cornerCount; ++i) {
        float4 corner = sharedCorner[i];
        float2 offset = pixel - corner.xy;
        float distanceSquared = dot(offset, offset);
        if (distanceSquared > cornerSupportSquared) { continue; }

        uint spanIndex = sharedCornerIndex[i];
        // The junction is at the END of its span, so the flare takes the colour
        // of that span's last sample. `corner.w` is the layer's pitch scale.
        //
        // That sample's ALPHA is the burst: one when nothing is passing, and
        // several times that for as long as a head is on the junction. The
        // reference shows a brief white overexposed spot when light turns a
        // corner, which a constant weight on the ambient radiance cannot produce
        // — the junction was either always bright or never.
        float4 endSample = illumination[spanIndex * uniforms.samplesPerSpan
                                        + uniforms.samplesPerSpan - 1u];
        float3 radiance = endSample.rgb * endSample.a;
        float cornerScale = max(corner.w, 1e-3);
        accumulated += radiance * corner.z
                     * exp(-distanceSquared * uniforms.inverseTwoCornerSigmaSquared
                           / (cornerScale * cornerScale));
    }

    // Unconditional, and it has to be. This texture has no load action — the
    // kernel is its only writer — so a pixel that was skipped would still be
    // showing whatever the last frame put there.
    destination.write(float4(accumulated * uniforms.glowScale, 1.0), pixelIndex);
}
