//
//  LPIllumination.metal
//  Where the light is, this frame. The one pass whose output changes between
//  frames, and the only one that has ever heard of the clock.
//
//  It writes one premultiplied linear RGB value per SAMPLE POINT along each span,
//  and the tile kernel interpolates between them. Two things about that are worth
//  stating, because both are load-bearing and neither is obvious:
//
//  **It stores radiance, never hue.** A span runs magenta to teal as a pulse
//  crosses it, and at 4K the sample points are sixteen pixels apart. Storing a
//  hue angle and lerping it between two samples would band, and worse, would pass
//  through hues that are not in the sequence — the short way round from magenta
//  to teal goes through blue, which is not what the reference does. Resolving to
//  RGB first makes the interpolation a straight-line blend of two colours that
//  are both correct.
//
//  **The white-hot clip is NOT applied here.** It is a nonlinearity, so applying
//  it per sample and then interpolating is not the same as interpolating and then
//  applying it, and only the second one is right. The clip happens in the tone
//  map, per pixel, at the very end.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

constexpr sampler paletteSampler(coord::normalized,
                                 address::repeat,
                                 filter::linear);

/// One thread per sample point on every span.
///
/// Dispatched at CAPACITY times the sample count, not at the live span count.
/// The CPU does not know how many spans the build produced and deliberately never
/// asks — see the note on `LPBinningUniforms` — so the bound comes from the
/// buffer's size and the kernel drops the tail itself. At four thousand spans and
/// thirty-two samples that is 131072 threads whatever the picture is doing, which
/// takes a GPU rather less time than reading a counter back would have taken the
/// CPU.
kernel void kernel_illuminate_spans(device const LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                                    device const float4 *spanGeometry [[buffer(LPBufferSpanGeometry)]],
                                    device const uint *counters [[buffer(LPBufferCounters)]],
                                    device const LPRunnerSegment *segments [[buffer(LPBufferRunnerSegments)]],
                                    device const uint *runnerIndices [[buffer(LPBufferRunnerIndices)]],
                                    device const uint *runnerBinCounts [[buffer(LPBufferRunnerBinCounts)]],
                                    device const uint *runnerBinOffsets [[buffer(LPBufferRunnerBinOffsets)]],
                                    device float4 *illumination [[buffer(LPBufferIllumination)]],
                                    texture2d<float> palette [[texture(LPTexturePalette)]],
                                    constant LPIlluminationUniforms &uniforms [[buffer(LPBufferSettings)]],
                                    uint threadIndex [[thread_position_in_grid]]) {
    uint samplesPerSpan = uniforms.samplesPerSpan;
    uint spanIndex = threadIndex / samplesPerSpan;
    uint sampleIndex = threadIndex - spanIndex * samplesPerSpan;

    if (spanIndex >= counters[LPCounterSpanCount]) {
        illumination[threadIndex] = float4(0.0);
        return;
    }

    LPSpanAttributes attributes = spanAttributes[spanIndex];
    float4 geometry = spanGeometry[spanIndex];

    // Layer 0's numbers times this span's own scale. The layer index itself is
    // never needed — see the note on `LPSpanAttributes.pitchScale`.
    float cellPitch = uniforms.cellPitchPixels * attributes.pitchScale;

    float alongSpan = float(sampleIndex) / float(max(samplesPerSpan - 1u, 1u));
    float arcPixels = attributes.arcStartPixels
                    + alongSpan * uniforms.spanLengthPixels * attributes.pitchScale;

    float2 position = mix(geometry.xy, geometry.zw, alongSpan);
    float2 uv = position / float2(uniforms.viewportWidthPixels,
                                  uniforms.viewportHeightPixels);
    float regionHue = LPPalette::regionHueDegrees(saturate(uv));

    // ── Is this wire lit at all, right now ───────────────────────────────
    // A slow cycle per ROUTE. It was taken out while hunting a blink and put
    // back when measurement showed it was not the blink — the extra-short dash
    // falling between illumination samples was. See `LP_RUNNER_TINY_MIN`.
    float keep = LPKeep::weight(uniforms.seed, attributes.pathIndex,
                                uniforms.timeSeconds, attributes.keepPeriodSeconds,
                                LP_KEEP_DUTY, LP_KEEP_FADE_SECONDS);

    // ── Gaps in the grid, which move ─────────────────────────────────────
    // Keyed per CELL and on its own clock, so a side of the board goes dark for a
    // while and a different one lights up in its place. The mesh keeps its
    // density; the holes in it wander.
    float gridGap = LPKeep::weight(uniforms.seed ^ 0x51ED270Bu, spanIndex,
                                   uniforms.timeSeconds,
                                   LP_GRID_GAP_PERIOD_SECONDS * uniforms.gridGapScale,
                                   1.0 - uniforms.gridGapShare,
                                   LP_GRID_GAP_FADE_SECONDS);

    // ── The bare grid ────────────────────────────────────────────────────
    // The grid is a complete rotated checkerboard and is drawn as one, faintly,
    // whether or not a particle has been near it. The particles still draw the
    // BRIGHT wire on top — that is what turns over — but they are now light
    // travelling over a structure rather than the only reason a structure exists.
    float3 gridColour = palette.sample(paletteSampler,
                                       float2(LPPalette::coordinate(regionHue), 0.5)).rgb;
    float3 radiance = ToneMapping::applySaturation(gridColour, LP_LATTICE_BASE_SATURATION)
                    * (LP_LATTICE_BASE_RADIANCE * attributes.radianceScale * gridGap);

    // ── The runners on this route ────────────────────────────────────────
    // Exactly the ones `kernel_bin_runners` put in this route's bin, which is a
    // handful rather than the whole pool — and their state is already resolved,
    // so what happens per sample is a load and a dash test. Nothing here hashes
    // anything, which is the point of the two passes upstream.
    //
    // There is no second generation to evaluate. A runner is a bounded dash with
    // no tail trailing off it, and its life fades out before the next one begins,
    // so the life before this one contributes precisely zero.
    // The junction sits at the END of a span, so only the last sample of a span
    // is ever asked about a flare — see `LPBufferCorners` and the corner loop in
    // the raster kernel, which reads exactly that sample.
    bool atCorner = sampleIndex == samplesPerSpan - 1u;
    float flare = 0.0;

    uint runnerCount = runnerBinCounts[attributes.pathIndex];
    uint groupBase = runnerBinOffsets[attributes.pathIndex];
    for (uint slot = 0u; slot < runnerCount; ++slot) {
        LPRunnerSegment segment = segments[runnerIndices[groupBase + slot]];
        // Arc is a position on the ROUTE; the dash is measured along the
        // runner's own WALK. The two are the same thing only when the runner
        // happens to be travelling the way the route was built, which is exactly
        // what stopped being guaranteed when detours arrived.
        if (arcPixels < segment.arcLowPixels - 0.5
            || arcPixels > segment.arcHighPixels + 0.5) { continue; }
        float walkDistance = segment.distanceAtArcLow
                           + segment.arcDirection * (arcPixels - segment.arcLowPixels);
        float behind = segment.headDistance - walkDistance;
        if (behind < 0.0 || behind > segment.dashLengthPixels) { continue; }

        float level = LPRunner::dashBrightness(behind, segment.dashLengthPixels,
                                               uniforms.spanLengthPixels
                                                   * segment.pitchScale);
        if (level <= 0.0) { continue; }
        level *= LPRunner::sparkle(arcPixels, cellPitch, uniforms.sparkleStrength);

        if (atCorner) {
            flare += LPRunner::cornerFlare(behind, uniforms.spanLengthPixels
                                                       * segment.pitchScale);
        }

        // Hue advances with how far into the dash this point is, which is the
        // measured sweep. Behind the head rather than along the route, so a long
        // wire lit by one runner reads as one gradient.
        float hue = LPPalette::hueAtArc(regionHue, segment.hueOffsetDegrees,
                                        saturate(behind
                                                 / max(segment.dashLengthPixels, 1.0)),
                                        uniforms.hueSweepScale);
        float3 colour = palette.sample(paletteSampler,
                                       float2(LPPalette::coordinate(hue), 0.5)).rgb;
        // `keep` scales the RUNNER light only. The grid underneath does not come
        // and go — it is the thing the light is travelling over.
        // **The runner's light is gated by the CELL it is on, not just by its
        // own dash.** Both `keep` and `gridGap` multiply it, which is what stops
        // a runner lighting a cell the grid says is dark — and therefore what
        // stops light appearing on the far side of an intersection, on a wire
        // whose own cell is closed.
        //
        // Both were removed while hunting a blink, on the reasoning that a hole
        // in the grid should not erase light travelling over it. Measurement
        // then showed neither was the blink (the extra-short dash falling
        // between illumination samples was), and taking them out had let a
        // runner light cells that were supposed to be off. Restored.
        radiance += colour * (level * segment.radiance * attributes.radianceScale
                              * keep * gridGap);
    }

    // The alpha channel carries the junction flare. It is free — nothing has ever
    // read it — and putting it here rather than in a buffer of its own means the
    // raster kernel picks it up in the same sixteen-byte load it was already
    // doing for the corner's colour. `keep` and `gridGap` scale it for the same
    // reason they scale the runner light: a junction on a wire that is currently
    // dark must not flash.
    illumination[threadIndex] = float4(radiance, 1.0 + flare * keep * gridGap);
}
