import Foundation

/// One frame's worth of uniforms, and the single place a setting becomes one.
///
/// It allocates nothing and touches no Metal object. The renderer calls `make`,
/// gets a value back, and hands its members to `setBytes` — which is the whole
/// of the per-frame CPU work in this project, and is why there is no profile of
/// it worth taking.
///
/// The split matters more than it looks. Every conversion from a human-facing
/// number to a shader-facing one — a sigma in cell pitches becoming a reciprocal
/// in pixels, a duty scale becoming a clamp — happens HERE and nowhere else, so
/// there is exactly one place to look when the picture disagrees with the
/// slider, and no chance of two passes disagreeing about what a setting meant.
struct LatticeFrame {
    /// The four independent counts as cumulative runner indices.
    ///
    /// **Accumulated here and nowhere else.** The panel offers four counts that
    /// do not interact, and the shader wants three numbers it can compare an
    /// index against — so the running total happens once per frame on the CPU
    /// rather than per runner on the GPU, and there is exactly one place where
    /// "what the slider says" becomes "what the board does".
    ///
    /// Nothing here can overflow the pool: four times `countMaximum` IS
    /// `populationMaximum`, which is what lets the counts be independent.
    static func cumulativeCounts(_ counts: [Int]) -> (tiny: UInt32, short: UInt32,
                                                      medium: UInt32, total: UInt32) {
        let tiny = counts[0]
        let short = tiny + counts[1]
        let medium = short + counts[2]
        let total = min(medium + counts[3], RunnerPool.populationMaximum)
        return (UInt32(tiny), UInt32(short), UInt32(medium), UInt32(total))
    }

    var geometry: LatticeGeometry
    var lattice: LPLatticeUniforms
    var binning: LPBinningUniforms
    var illumination: LPIlluminationUniforms
    var raster: LPRasterUniforms
    var composite: LPCompositeUniforms

    static func make(pixelWidth: Int, pixelHeight: Int,
                     timeSeconds: Float,
                     params: LatticeParams,
                     options: RenderOptions) -> LatticeFrame {
        let counts = Self.cumulativeCounts(params.runnerCounts)
        let geometry = LatticeSpace.geometry(pixelWidth: pixelWidth,
                                             pixelHeight: pixelHeight,
                                             density: params.gridDensity)
        // Layer 0's, which is the coarsest. Every per-layer value the shaders
        // need is this times the span's own `pitchScale`.
        let pitch = geometry.basePitchPixels

        // ── The layers ───────────────────────────────────────────────────
        // ── One uniform carries every layer ──────────────────────────────
        // So each build kernel is a single dispatch over all of them rather than
        // one dispatch each. The Clang importer maps the C array to a Swift
        // tuple, which cannot be written into by index — so the slots are
        // reached through a pointer instead.
        //
        // This used to build a heap `[LPLayerGeometry]` and copy it in. Three
        // allocations a frame is not a measurable cost at this size, but the
        // frame path is supposed to allocate nothing, and a claim that is nearly
        // true is worse than one that is not made.
        var lattice = LPLatticeUniforms()
        lattice.layerCount = UInt32(geometry.layers.count)
        lattice.cellsPerLayer = UInt32(LatticeGrid.cellsPerLayer)
        lattice.verticesPerLayer = UInt32(LatticeGrid.verticesPerLayer)
        lattice.halfEdgesPerLayer = UInt32(LatticeGrid.halfEdgesPerLayer)
        lattice.straightRunBias = LatticeGrid.straightRunBias

        withUnsafeMutablePointer(to: &lattice.layers) { first in
            let slots = UnsafeMutableBufferPointer(start: first,
                                                   count: LatticeLayerStorage.capacity)
            geometry.layers.forEachIndexed { index, layer in
                slots[index] = LPLayerGeometry(
                    // Each layer gets its own maze from the same seed. Without
                    // the mix they would be the same pattern at several scales,
                    // which reads as a moire rather than as depth.
                    seed: Hashing.combine(params.seed, UInt32(index) &+ 1),
                    latticeColumns: UInt32(layer.latticeColumns),
                    latticeRows: UInt32(layer.latticeRows),
                    cellCount: UInt32(layer.cellCount),
                    vertexColumns: UInt32(layer.vertexColumns),
                    vertexRows: UInt32(layer.vertexRows),
                    halfEdgeCount: UInt32(layer.halfEdgeCount),
                    cellPitchPixels: layer.cellPitchPixels,
                    latticeOriginXPixels: layer.originXPixels,
                    latticeOriginYPixels: layer.originYPixels,
                    pitchScale: layer.pitchScale,
                    radianceScale: layer.radianceScale,
                    speedScale: layer.speedScale,
                    keepPeriodSeconds: layer.keepPeriodSeconds)
            }
        }

        let binning = LPBinningUniforms(
            tileColumns: UInt32(geometry.tileColumns),
            tileRows: UInt32(geometry.tileRows),
            tileCount: UInt32(geometry.tileCount),
            spanSupportRadiusPixels: geometry.spanSupportRadiusPixels,
            cornerSupportRadiusPixels: geometry.cornerSupportRadiusPixels)

        // ── Hoisted out of the initialiser on purpose ────────────────────
        // Swift's type checker gives up on an initialiser this wide when the
        // arguments are themselves expressions — "unable to type-check in
        // reasonable time" is what it says. Naming each one first is not style,
        // it is what makes the file compile.
        //
        // Clamped here rather than trusted from the panel: a gap share of one
        // would make every cell dark for its whole cycle and the board would
        // simply not be there, and a population from a stale settings file must
        // not walk off the end of a buffer.
        let gapShare = min(max(params.gridGapShare, LatticeGrid.gapShareMinimum),
                           LatticeGrid.gapShareMaximum)
        let gapDrift = max(params.gridGapScale, 0.05)
        let speedScale = max(params.runnerSpeedScale, 0.01)
        let radianceScale = max(params.runnerRadianceScale, 0)
        let sparkle = max(params.sparkleStrength, 0)
        let edgeBlur: Float = options.edgeBlurEnabled ? 1 : 0
        let shape = geometry.layers.first

        let illumination = LPIlluminationUniforms(
            seed: params.seed,
            samplesPerSpan: UInt32(geometry.samplesPerSpan),
            timeSeconds: timeSeconds,
            cellPitchPixels: pitch,
            spanLengthPixels: geometry.baseSpanLengthPixels,
            viewportWidthPixels: Float(pixelWidth),
            viewportHeightPixels: Float(pixelHeight),
            runnerSpeedScale: speedScale,
            runnerRadianceScale: radianceScale,
            hueSweepScale: params.hueSweepScale,
            sparkleStrength: sparkle,
            gridGapScale: gapDrift,
            gridGapShare: gapShare,
            latticeColumns: UInt32(shape?.latticeColumns ?? 0),
            latticeRows: UInt32(shape?.latticeRows ?? 0),
            cumulativeCountTiny: counts.tiny,
            cumulativeCountShort: counts.short,
            cumulativeCountMedium: counts.medium,
            runnerPopulation: counts.total,
            latticeOriginXPixels: shape?.originXPixels ?? 0,
            latticeOriginYPixels: shape?.originYPixels ?? 0)

        // The profile's sigmas are fractions of the cell pitch, and the kernel
        // wants them as `1 / 2 sigma^2` — the form the exponent uses. Doing the
        // two divisions here rather than per texel is not micro-optimisation: the
        // tile kernel evaluates this profile something like eleven million times
        // a frame, and a reciprocal is not free at that rate.
        let coreSigma = max(NeonProfile.coreSigmaPitch * pitch, 0.35)
        let haloSigma = max(NeonProfile.haloSigmaPitch * pitch, 1)
        let cornerSigma = max(NeonProfile.cornerSigmaPitch * pitch, 1)

        let raster = LPRasterUniforms(
            viewportWidthPixels: UInt32(pixelWidth),
            viewportHeightPixels: UInt32(pixelHeight),
            tileColumns: UInt32(geometry.tileColumns),
            tileRows: UInt32(geometry.tileRows),
            samplesPerSpan: UInt32(geometry.samplesPerSpan),
            inverseTwoCoreSigmaSquared: 1 / (2 * coreSigma * coreSigma),
            inverseTwoHaloSigmaSquared: 1 / (2 * haloSigma * haloSigma),
            inverseTwoCornerSigmaSquared: 1 / (2 * cornerSigma * cornerSigma),
            spanSupportRadiusPixels: geometry.spanSupportRadiusPixels,
            cornerSupportRadiusPixels: geometry.cornerSupportRadiusPixels,
            aberrationStrength: options.aberrationEnabled
                ? Float(LP_ABERRATION_STRENGTH) : 0,
            glowScale: max(params.glowScale, 0))

        let composite = LPCompositeUniforms(
            viewportWidthPixels: Float(pixelWidth),
            viewportHeightPixels: Float(pixelHeight),
            timeSeconds: timeSeconds,
            exposure: max(params.exposure, 0),
            saturation: CompositeChain.saturation,
            bloomIntensity: options.bloomEnabled ? max(params.bloomIntensity, 0) : 0,
            vignetteStrength: CompositeChain.vignetteStrength,
            vignetteStart: CompositeChain.vignetteStart,
            grainStrength: CompositeChain.grainStrength,
            aberrationBloomTexels: options.aberrationEnabled
                ? CompositeChain.aberrationBloomTexels : 0,
            // Nothing to scale by resolution: the blur comes from reading
            // downsampled copies of the scene, and those are fractions of the
            // drawable rather than counts of texels.
            edgeBlurStrength: edgeBlur)

        return LatticeFrame(geometry: geometry, lattice: lattice, binning: binning,
                            illumination: illumination, raster: raster,
                            composite: composite)
    }
}
