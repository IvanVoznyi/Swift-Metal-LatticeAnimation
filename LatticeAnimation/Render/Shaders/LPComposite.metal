//
//  LPComposite.metal
//  The bloom chain, and the one triangle that turns radiance into a drawable.
//
//  There is no bloom UPSAMPLE kernel. The composite samples all five downsample
//  levels and sums them with fixed weights, which is one kernel and one texture
//  chain fewer than a progressive upsample. A progressive upsample earns its cost
//  when it has detail to reconstruct below the dither floor; every source of glow
//  in this picture is already a smooth Gaussian halo, so there is nothing there
//  for it to reconstruct.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

constexpr sampler linearSampler(coord::normalized,
                                address::clamp_to_edge,
                                filter::linear);

// ─── The bloom chain ──────────────────────────────────────────────────────

kernel void kernel_bloom_prefilter(texture2d<float> scene [[texture(LPTextureSource)]],
                                   texture2d<float, access::write> destination [[texture(LPTextureDestination)]],
                                   constant LPBloomUniforms &uniforms [[buffer(LPBufferSettings)]],
                                   uint2 texel [[thread_position_in_grid]]) {
    if (texel.x >= uniforms.destinationWidth || texel.y >= uniforms.destinationHeight) {
        return;
    }
    float2 coordinate = (float2(texel) + 0.5)
                      / float2(float(uniforms.destinationWidth),
                               float(uniforms.destinationHeight));
    float3 colour = scene.sample(linearSampler, coordinate).rgb;
    destination.write(float4(BloomChain::prefilter(colour, uniforms.bloomKnee), 1.0), texel);
}

/// The thirteen-tap downsample.
///
/// Not a box filter, and the difference is visible in motion rather than in a
/// still: a box has a frequency response with lobes that a slowly moving bright
/// wire walks straight through, and the visible result is the bloom crawling and
/// flickering as the picture moves. The extra nine taps buy a response that does
/// not do that.
kernel void kernel_bloom_downsample(texture2d<float> source [[texture(LPTextureSource)]],
                                    texture2d<float, access::write> destination [[texture(LPTextureDestination)]],
                                    constant LPBloomUniforms &uniforms [[buffer(LPBufferSettings)]],
                                    uint2 texel [[thread_position_in_grid]]) {
    if (texel.x >= uniforms.destinationWidth || texel.y >= uniforms.destinationHeight) {
        return;
    }
    float2 destinationSize = float2(float(uniforms.destinationWidth),
                                    float(uniforms.destinationHeight));
    float2 coordinate = (float2(texel) + 0.5) / destinationSize;
    float2 step = 1.0 / float2(source.get_width(), source.get_height());

    float3 centre = source.sample(linearSampler, coordinate).rgb;
    float3 inner = source.sample(linearSampler, coordinate + step * float2(-1.0, -1.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2( 1.0, -1.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2(-1.0,  1.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2( 1.0,  1.0)).rgb;
    float3 sides = source.sample(linearSampler, coordinate + step * float2(-2.0, 0.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2( 2.0, 0.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2(0.0, -2.0)).rgb
                 + source.sample(linearSampler, coordinate + step * float2(0.0,  2.0)).rgb;
    float3 corners = source.sample(linearSampler, coordinate + step * float2(-2.0, -2.0)).rgb
                   + source.sample(linearSampler, coordinate + step * float2( 2.0, -2.0)).rgb
                   + source.sample(linearSampler, coordinate + step * float2(-2.0,  2.0)).rgb
                   + source.sample(linearSampler, coordinate + step * float2( 2.0,  2.0)).rgb;

    float3 result = centre * 0.125 + inner * 0.125 + sides * 0.0625 + corners * 0.03125;
    destination.write(float4(result, 1.0), texel);
}

// ─── The drawable ─────────────────────────────────────────────────────────

struct FullscreenVertex {
    float4 position [[position]];
    float2 coordinate;
};

/// One triangle, not two. A quad's diagonal seam is a real cost — the two
/// triangles' quads are shaded separately along it — and there is nothing a
/// second triangle buys.
vertex FullscreenVertex vertex_fullscreen(uint vertexIndex [[vertex_id]]) {
    float2 coordinate = float2((vertexIndex << 1u) & 2u, vertexIndex & 2u);
    FullscreenVertex out;
    out.coordinate = coordinate;
    out.position = float4(coordinate * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return out;
}

/// How defocused this height is, in [0, 1].
///
/// Zero through the middle of the frame, ramping to one at the top and bottom
/// edges. Smoothstep rather than a linear ramp because the eye finds the kink in
/// the first derivative of sharpness and reads it as a line across the picture.
inline float edgeBlurWeight(float verticalCoordinate) {
    float band = max(float(LP_EDGE_BLUR_BAND), 1e-3);
    float fromEdge = min(verticalCoordinate, 1.0 - verticalCoordinate);
    return 1.0 - smoothstep(0.0, band, fromEdge);
}

/// The scene, defocused by `weight`.
///
/// **Three sources crossfaded, not a wide tap pattern.** The sharp scene, a
/// quarter-area copy of it and a sixteenth-area copy, each produced by the same
/// thirteen-tap downsample the bloom uses. A bilinear read of a downsampled
/// texture is a smooth blur by construction, where a sparse disc on the
/// full-resolution scene gives one visible copy of a wire per tap — which is
/// what the first version of this did, and it looked like a comb rather than a
/// defocus.
///
/// The two halves of the crossfade are what make the ramp read as focus pulling
/// rather than as a dissolve: the first half loses the fine detail, the second
/// loses the shape.
inline float3 defocusedScene(texture2d<float> scene,
                             texture2d<float> near, texture2d<float> far,
                             float2 coordinate, float weight) {
    if (weight <= 0.001) { return scene.sample(linearSampler, coordinate).rgb; }

    float3 sharp = scene.sample(linearSampler, coordinate).rgb;
    if (weight <= 0.5) {
        float3 nearBlur = near.sample(linearSampler, coordinate).rgb;
        return mix(sharp, nearBlur, saturate(weight * 2.0));
    }
    float3 nearBlur = near.sample(linearSampler, coordinate).rgb;
    float3 farBlur = far.sample(linearSampler, coordinate).rgb;
    return mix(nearBlur, farBlur, saturate(weight * 2.0 - 1.0));
}

fragment float4 fragment_composite(FullscreenVertex in [[stage_in]],
                                   texture2d<float> scene [[texture(LPTextureScene)]],
                                   texture2d<float> bloom0 [[texture(LPTextureBloom + 0)]],
                                   texture2d<float> bloom1 [[texture(LPTextureBloom + 1)]],
                                   texture2d<float> bloom2 [[texture(LPTextureBloom + 2)]],
                                   texture2d<float> bloom3 [[texture(LPTextureBloom + 3)]],
                                   texture2d<float> bloom4 [[texture(LPTextureBloom + 4)]],
                                   texture2d<float> defocusNear [[texture(LPTextureDefocusNear)]],
                                   texture2d<float> defocusFar [[texture(LPTextureDefocusFar)]],
                                   constant LPCompositeUniforms &uniforms [[buffer(LPBufferSettings)]]) {
    float2 coordinate = in.coordinate;
    float2 viewport = float2(uniforms.viewportWidthPixels, uniforms.viewportHeightPixels);
    float2 fromCentre = coordinate - 0.5;
    float radial = length(fromCentre) * 2.0 / M_SQRT2_F;

    // ── The lens, on the bloom only ──────────────────────────────────────
    // The wires got their aberration geometrically, in the tile kernel, where a
    // one-pixel line can actually be fringed. Here the source is a heavily
    // blurred texture with no fine detail to lose, so a texture-space offset is
    // both cheap and correct — and this is the part of the effect that reads as a
    // lens rather than as a wire.
    float2 aberration = fromCentre * (uniforms.aberrationBloomTexels / viewport.y);
    float3 glow;
    {
        float2 red = coordinate + aberration;
        float2 blue = coordinate - aberration;
        float3 level0 = float3(bloom0.sample(linearSampler, red).r,
                               bloom0.sample(linearSampler, coordinate).g,
                               bloom0.sample(linearSampler, blue).b);
        float3 level1 = float3(bloom1.sample(linearSampler, red).r,
                               bloom1.sample(linearSampler, coordinate).g,
                               bloom1.sample(linearSampler, blue).b);
        float3 level2 = bloom2.sample(linearSampler, coordinate).rgb;
        float3 level3 = bloom3.sample(linearSampler, coordinate).rgb;
        float3 level4 = bloom4.sample(linearSampler, coordinate).rgb;
        // The two finest levels carry the aberration; the coarse ones are blurred
        // far past the offset and sampling them three times would be three times
        // the bandwidth for a difference below the dither step.
        glow = level0 * 0.3125 + level1 * 0.2500 + level2 * 0.1875
             + level3 * 0.1563 + level4 * 0.0937;
    }

    // ── Order matters, all the way down ──────────────────────────────────
    // Background, scene and glow are all LINEAR RADIANCE and add as light does.
    // Everything after this point is display, and each step assumes the one
    // before it has happened.
    //
    // The background goes through `inverseAcesFilmic` first, and is divided by
    // the exposure, so that the tone map and the exposure below hand it back
    // unchanged: the four hex values were MEASURED off a finished frame, so they
    // are where the background should END, not radiance it should start from.
    // See the note on `ToneMapping::inverseAcesFilmic`. The practical effect is
    // that the exposure slider brightens the light in the picture and leaves the
    // room it is in alone, which is also the more useful control.
    float3 background = ToneMapping::inverseAcesFilmic(LPBackground::fourCorner(coordinate))
                      / max(uniforms.exposure, 1e-3);
    // The scene is defocused toward the top and bottom edges; the glow is not.
    // Bloom is already a very wide blur, so blurring it again is a difference
    // below the dither step for twelve more taps of bandwidth.
    float blurWeight = uniforms.edgeBlurStrength * edgeBlurWeight(coordinate.y);
    float3 colour = background
                  + defocusedScene(scene, defocusNear, defocusFar,
                                   coordinate, blurWeight)
                  + glow * uniforms.bloomIntensity;

    colour *= uniforms.exposure;
    colour *= ToneMapping::vignette(radial, uniforms.vignetteStrength,
                                    uniforms.vignetteStart);
    colour = ToneMapping::acesFilmic(colour);
    colour = ToneMapping::applySaturation(colour, uniforms.saturation);
    colour = ToneMapping::encodeSRGB(colour);

    // ── Grain and dither, after the encode and not before ────────────────
    // Both exist to break up quantisation in the DISPLAY's code values, and the
    // quantisation happens after the transfer function. Applying them in linear
    // would make them a hundred times stronger in the shadows than in the
    // highlights, which on a picture that is almost entirely shadow is not a
    // subtle mistake.
    float2 pixel = coordinate * viewport;
    uint noise = LPHash::combine(uint(pixel.x), uint(pixel.y),
                                 uint(uniforms.timeSeconds * 60.0));
    float grain = LPHash::unitFloat(noise) - 0.5;
    colour += grain * uniforms.grainStrength;
    // A triangular dither of one code value, so the eight-bit drawable's steps
    // land as noise rather than as the contour rings a dark gradient otherwise
    // shows.
    float dither = (LPHash::unitFloat(LPHash::pcg32(noise)) - 0.5) / LP_DITHER_STEPS;
    return float4(saturate(colour + dither), 1.0);
}
