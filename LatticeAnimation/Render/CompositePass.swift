import Foundation
import Metal

/// The bloom chain and the drawable.
///
/// Split into two calls because the frame is: `encodeBloom` goes into the one
/// compute encoder with everything else, and `encodeComposite` opens the single
/// render encoder that ends the frame.
///
/// ── What the chain actually is ────────────────────────────────────────────
///
/// A wire in this picture is a hairline — under two pixels of core at 4K — and a
/// hairline cannot glow on its own. The glow is a blur wide enough to be seen
/// across a cell, which is tens of pixels, and a Gaussian that wide costs a
/// kernel of that many taps per pixel. A PYRAMID gets the same result for a
/// constant number of taps: each level halves the resolution with a fixed
/// thirteen-tap filter, so the same thirteen taps at level four reach sixteen
/// times as far across the original image as they do at level zero, and summing
/// the levels approximates one very wide kernel out of five narrow ones.
///
/// So the passes are: PREFILTER, which reads the HDR scene and keeps only what is
/// bright enough to bloom — `bloomKnee` is the soft threshold, soft because a
/// hard one makes a wire pop into glowing as it brightens; then DOWNSAMPLE, once
/// per level, each reading the level above it. There is no upsample pass. The
/// fragment shader samples all five levels directly and weights them, which is
/// one read per level per pixel against a whole extra pyramid of writes.
///
/// The chain runs on `textures.bloom`, which `LatticeTextures` allocates once at
/// the largest drawable seen and never reallocates — see the note there. The
/// levels are half-sized in turn, so level four is a sixteenth of the frame in
/// each direction and the whole pyramid costs about a third of one full-size
/// texture.
final class CompositePass: LatticePass {
    private let prefilterPipeline: MTLComputePipelineState
    private let downsamplePipeline: MTLComputePipelineState
    private let compositePipeline: MTLRenderPipelineState

    /// `LatticePass` wants a device-only initialiser, but the render pipeline has
    /// to agree with the drawable's pixel format, so the real one takes it too.
    /// This exists to satisfy the protocol and is never called.
    convenience init?(device: MTLDevice) {
        self.init(device: device, drawableFormat: .bgra8Unorm)
    }

    init?(device: MTLDevice, drawableFormat: MTLPixelFormat) {
        guard let library = Self.makeLibrary(device: device),
              let prefilter = Self.computePipeline(library, "kernel_bloom_prefilter"),
              let downsample = Self.computePipeline(library, "kernel_bloom_downsample"),
              let vertexFunction = library.makeFunction(name: "vertex_fullscreen"),
              let fragmentFunction = library.makeFunction(name: "fragment_composite")
        else { return nil }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "composite"
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = drawableFormat
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        else { return nil }

        self.prefilterPipeline = prefilter
        self.downsamplePipeline = downsample
        self.compositePipeline = pipeline
    }

    /// Prefilter into level zero, then halve repeatedly.
    ///
    /// Every dispatch is sized by the DESTINATION, which is what makes the loop
    /// correct without any special case: the kernel derives its tap spacing from
    /// the source texture's own dimensions, so the thread count follows the
    /// smaller texture and the filter footprint follows from the size ratio
    /// rather than from anything passed in.
    ///
    /// No barrier between levels, and none is needed. Metal hazard-tracks reads
    /// and writes of the same resource within a compute encoder, so level `n`
    /// waiting on level `n - 1` is arranged by the encoder rather than by this
    /// loop — which is also why the whole chain can share the one encoder that
    /// the rest of the frame is already using.
    func encodeBloom(_ frame: inout LatticeFrame, textures: LatticeTextures,
                     in encoder: MTLComputeCommandEncoder) {
        guard let scene = textures.scene, !textures.bloom.isEmpty else { return }

        encoder.setComputePipelineState(prefilterPipeline)
        var prefilterUniforms = LPBloomUniforms(
            destinationWidth: UInt32(textures.bloom[0].width),
            destinationHeight: UInt32(textures.bloom[0].height),
            bloomKnee: CompositeChain.bloomKnee)
        encoder.setTexture(scene, at: LPTextureSource)
        encoder.setTexture(textures.bloom[0], at: LPTextureDestination)
        encoder.setUniform(&prefilterUniforms)
        encoder.dispatchPlanar(prefilterPipeline,
                               width: textures.bloom[0].width,
                               height: textures.bloom[0].height)

        // ── The defocus copies of the scene ──────────────────────────
        // Skipped entirely when the effect is off. The fragment shader returns
        // on the same test before it reads them, so the textures are simply left
        // holding whatever they last held — and NOT clearing them is the point:
        // two dispatches over a fifth of the frame's pixels is real work to do
        // for a picture nobody asked for.
        // The same downsample kernel, run on the SCENE rather than on the
        // bright-pass, because the bands have to blur the whole picture and not
        // only the parts that bloom. Two levels: quarter and sixteenth of the
        // pixels. Reusing the kernel is not a shortcut — a downsample is a
        // downsample, and a second copy of the same thirteen taps would be a
        // second place for the weights to drift.
        encoder.setComputePipelineState(downsamplePipeline)
        for level in 0..<(frame.composite.edgeBlurStrength > 0 ? textures.defocus.count : 0) {
            let source = level == 0 ? scene : textures.defocus[level - 1]
            var uniforms = LPBloomUniforms(
                destinationWidth: UInt32(textures.defocus[level].width),
                destinationHeight: UInt32(textures.defocus[level].height),
                bloomKnee: CompositeChain.bloomKnee)
            encoder.setTexture(source, at: LPTextureSource)
            encoder.setTexture(textures.defocus[level], at: LPTextureDestination)
            encoder.setUniform(&uniforms)
            encoder.dispatchPlanar(downsamplePipeline,
                                   width: textures.defocus[level].width,
                                   height: textures.defocus[level].height)
        }

        for level in 1..<textures.bloom.count {
            var uniforms = LPBloomUniforms(
                destinationWidth: UInt32(textures.bloom[level].width),
                destinationHeight: UInt32(textures.bloom[level].height),
                bloomKnee: CompositeChain.bloomKnee)
            encoder.setTexture(textures.bloom[level - 1], at: LPTextureSource)
            encoder.setTexture(textures.bloom[level], at: LPTextureDestination)
            encoder.setUniform(&uniforms)
            encoder.dispatchPlanar(downsamplePipeline,
                                   width: textures.bloom[level].width,
                                   height: textures.bloom[level].height)
        }
    }

    /// The one render pass in the frame: scene plus bloom, tone mapped, to the
    /// drawable.
    ///
    /// **Three vertices and no vertex buffer.** `vertex_fullscreen` computes the
    /// corners of a single oversized triangle from `vertex_id` alone. A triangle
    /// rather than a quad because a quad is two triangles meeting on a diagonal,
    /// and the GPU shades that seam twice; one triangle big enough to cover the
    /// viewport has no seam.
    ///
    /// All five bloom levels are bound at consecutive texture slots and read in
    /// the fragment shader, which is where the pyramid is summed — see the note
    /// on the type. The tone map runs there too, per pixel and at the very end,
    /// because it is a nonlinearity: applying it earlier and then interpolating
    /// or blurring is not the same picture.
    func encodeComposite(_ frame: inout LatticeFrame, textures: LatticeTextures,
                         into target: MTLRenderPassDescriptor,
                         in command: MTLCommandBuffer) {
        guard let scene = textures.scene,
              textures.bloom.count >= CompositeChain.bloomLevels,
              textures.defocus.count >= 2,
              let encoder = command.makeRenderCommandEncoder(descriptor: target)
        else { return }
        encoder.label = "composite"

        var uniforms = frame.composite
        encoder.setRenderPipelineState(compositePipeline)
        encoder.setFragmentTexture(scene, at: LPTextureScene)
        encoder.setFragmentTexture(textures.defocus[0], at: LPTextureDefocusNear)
        encoder.setFragmentTexture(textures.defocus[1], at: LPTextureDefocusFar)
        for level in 0..<CompositeChain.bloomLevels {
            encoder.setFragmentTexture(textures.bloom[level],
                                       index: Int(LPTextureBloom.rawValue) + level)
        }
        encoder.setFragmentUniform(&uniforms)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
