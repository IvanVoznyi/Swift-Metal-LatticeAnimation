import Foundation

/// Every constant in the app comes from `LPBridge.h`, which Metal includes
/// directly. These enums are the Swift-side re-export and nothing more — they
/// exist so Swift can say `TileGrid.tileWidth` instead of `Int(LP_TILE_WIDTH)`
/// at thirty call sites, not so that a value can be stated a second time.
///
/// If a number needs changing, it changes in the header. Anything here that
/// spells out a literal is a bug waiting for the two languages to disagree.
///
/// The names deliberately mirror the `namespace` blocks in `LPShaderCommon.h`,
/// so the same idea is reached for by the same word in both languages. Those
/// namespaces carry an `LP` prefix and these enums do not, for the dull reason
/// that MSL has no module scoping and a namespace called `Palette` in a header
/// every shader includes is a collision waiting to happen.
///
/// Only the constants SWIFT actually reads are re-exported. Several of the
/// header's numbers — the sparkle frequency, the tail decay, the aberration
/// strength — are read solely by a shader, and giving them a Swift name nothing
/// ever calls would suggest a coupling that is not there. If one is missing from
/// here, that is why.

// ─── The lattice ──────────────────────────────────────────────────────────

enum LatticeGrid {
    static let pitchDivisor = Float(LP_LATTICE_PITCH_DIVISOR)
    static let layerCount = Int(LP_LAYER_COUNT)
    static let layerPitchRatio = Float(LP_LAYER_PITCH_RATIO)
    static let layerRadianceFalloff = Float(LP_LAYER_RADIANCE_FALLOFF)
    static let layerSpeedFalloff = Float(LP_LAYER_SPEED_FALLOFF)
    static let keepPeriodSeconds = Float(LP_KEEP_PERIOD_SECONDS)
    static let keepPeriodFalloff = Float(LP_KEEP_PERIOD_FALLOFF)
    static let overhangCells = Int(LP_LATTICE_OVERHANG_CELLS)
    static let columnsMaximum = Int(LP_LATTICE_COLUMNS_MAX)
    static let rowsMaximum = Int(LP_LATTICE_ROWS_MAX)
    static let straightRunBias = Float(LP_STRAIGHT_RUN_BIAS)
    static let gapShareDefault = Float(LP_GRID_GAP_SHARE_DEFAULT)
    static let gapShareMinimum = Float(LP_GRID_GAP_SHARE_MINIMUM)
    static let gapShareMaximum = Float(LP_GRID_GAP_SHARE_MAXIMUM)

    /// Per LAYER, and these are addressing bounds: cell `c` of layer `L` lives at
    /// `L * cellsPerLayer + c`, so the arrays are `layerCount` times this.
    static let cellsPerLayer = columnsMaximum * rowsMaximum
    static let verticesPerLayer = (columnsMaximum + 1) * (rowsMaximum + 1)
    static let halfEdgesPerLayer = cellsPerLayer * 2

    static let cellCapacity = cellsPerLayer * layerCount
    static let vertexCapacity = verticesPerLayer * layerCount
    static let halfEdgeCapacity = halfEdgesPerLayer * layerCount

    /// The GLOBAL span and path capacities, packed across every layer. Both are
    /// re-exports — see `LP_SPAN_CAPACITY` for where the numbers came from.
    ///
    /// Not `cellCapacity`. The addressing bounds above are per-layer worst cases
    /// that assume the grid clamps to its maximum, which happens only at an
    /// aspect past 32:9. The spans, by contrast, are packed contiguously by the
    /// scan, so this is a bound on what actually gets built rather than on what
    /// could be addressed.
    static let spanCapacity = Int(LP_SPAN_CAPACITY)
    static let pathCapacity = Int(LP_PATH_CAPACITY)
}

// ─── Sampling a span ──────────────────────────────────────────────────────

enum SpanSampling {
    static let spacingPixels = Float(LP_SAMPLE_SPACING_PIXELS)
    static let maximumPerSpan = Int(LP_SAMPLES_PER_SPAN_MAX)
    /// Two, because a span's illumination is interpolated between its samples and
    /// one sample is not a line. Named rather than written as a literal at the
    /// clamp, because it is a fact about interpolation and not a tuning choice.
    static let minimumPerSpan = 2
}

// ─── The pulses ───────────────────────────────────────────────────────────

/// The one sparkle number Swift reads. The frequency and the sharpness that go
/// with it stay in the header, because nothing outside a shader ever reads those.
enum Sparkle {
    static let strength = Float(LP_SPARKLE_STRENGTH)
}

/// The population. Swift owns the count and nothing else about a runner — the
/// lifetime, the speed, the size and the route are all drawn on the GPU from the
/// clock, and the shader header owns those formulas outright.
enum RunnerPool {
    /// Per CLASS, and four of them fit in the pool at once — so no count is ever
    /// clamped because another one is high. See `LP_RUNNER_COUNT_MAXIMUM`.
    static let countMaximum = Int(LP_RUNNER_COUNT_MAXIMUM)
    static let populationMaximum = Int(LP_RUNNER_POPULATION_MAXIMUM)

    static let countTinyDefault = Float(LP_RUNNER_COUNT_TINY_DEFAULT)
    static let countShortDefault = Float(LP_RUNNER_COUNT_SHORT_DEFAULT)
    static let countMediumDefault = Float(LP_RUNNER_COUNT_MEDIUM_DEFAULT)
    static let countLongDefault = Float(LP_RUNNER_COUNT_LONG_DEFAULT)

    static let journeySpansMinimum = Float(LP_RUNNER_JOURNEY_SPANS_MIN)
    static let journeySpansMaximum = Float(LP_RUNNER_JOURNEY_SPANS_MAX)
    static let smallJourneySpansMinimum = Float(LP_RUNNER_SMALL_JOURNEY_SPANS_MIN)
    static let smallJourneySpansMaximum = Float(LP_RUNNER_SMALL_JOURNEY_SPANS_MAX)

    static let speedSpansMean = Float(LP_RUNNER_SPEED_SPANS_MEAN)
    static let speedSpansSpread = Float(LP_RUNNER_SPEED_SPANS_SPREAD)
}

// ─── The wire ─────────────────────────────────────────────────────────────

enum NeonProfile {
    static let coreSigmaPitch = Float(LP_CORE_SIGMA_PITCH)
    static let haloSigmaPitch = Float(LP_HALO_SIGMA_PITCH)
    static let haloWeight = Float(LP_HALO_WEIGHT)
    static let supportSigmas = Float(LP_SUPPORT_SIGMAS)
    static let cornerSigmaPitch = Float(LP_CORNER_SIGMA_PITCH)
}

// ─── Tiles ────────────────────────────────────────────────────────────────

enum TileGrid {
    static let tileWidth = Int(LP_TILE_WIDTH)
    static let threadgroupHeight = Int(LP_RASTER_THREADGROUP_HEIGHT)
    static let spanBinCapacity = Int(LP_SPAN_BIN_CAPACITY)
    static let cornerBinCapacity = Int(LP_CORNER_BIN_CAPACITY)

    static let threadgroupThreads = tileWidth * threadgroupHeight

    /// The largest drawable the bin buffers are sized for, as a tile count.
    ///
    /// Not in `LPBridge.h`, because no shader reads it — a kernel is told the
    /// real `tileCount` in its uniform, and this is purely an allocation bound.
    /// Putting it in the shared contract would claim a coupling that does not
    /// exist.
    ///
    /// 32768 covers 8K UHD, which is 7680 x 4320 over 32-pixel tiles = 240 x 135
    /// = 32400. The buffers it sizes come to about 7 MB, which is what lets them
    /// be allocated ONCE at startup and never touched again by a resize; a
    /// drawable past it is refused by `resizeIfNeeded` rather than overflowed.
    static let maximumTileCount = 32768
}

// ─── The palette ──────────────────────────────────────────────────────────

enum PaletteMapping {
    static let size = Int(LP_PALETTE_SIZE)
    static let hueSweepDegrees = Float(LP_HUE_SWEEP)
    static let hueSweepLead = Float(LP_HUE_SWEEP_LEAD)
    static let regionHueTopLeftDegrees = Float(LP_REGION_HUE_TOP_LEFT)
    static let regionHueTopRightDegrees = Float(LP_REGION_HUE_TOP_RIGHT)
    static let regionHueBottomLeftDegrees = Float(LP_REGION_HUE_BOTTOM_LEFT)
    static let regionHueBottomRightDegrees = Float(LP_REGION_HUE_BOTTOM_RIGHT)
}

// ─── The background ───────────────────────────────────────────────────────

enum BackgroundGradient {
    static let topLeftHex = UInt32(LP_BACKGROUND_TOP_LEFT)
    static let topRightHex = UInt32(LP_BACKGROUND_TOP_RIGHT)
    static let bottomLeftHex = UInt32(LP_BACKGROUND_BOTTOM_LEFT)
    static let bottomRightHex = UInt32(LP_BACKGROUND_BOTTOM_RIGHT)
}

// ─── The composite ────────────────────────────────────────────────────────

enum CompositeChain {
    static let exposure = Float(LP_EXPOSURE)
    static let saturation = Float(LP_SATURATION)
    static let bloomLevels = Int(LP_BLOOM_LEVELS)
    static let bloomIntensity = Float(LP_BLOOM_INTENSITY)
    static let bloomKnee = Float(LP_BLOOM_KNEE)
    static let vignetteStrength = Float(LP_VIGNETTE_STRENGTH)
    static let vignetteStart = Float(LP_VIGNETTE_START)
    static let grainStrength = Float(LP_GRAIN_STRENGTH)
    static let aberrationBloomTexels = Float(LP_ABERRATION_BLOOM_TEXELS)
}

// ─── Drawing ──────────────────────────────────────────────────────────────

enum DrawSettings {
    static let clockWrapSeconds = Double(LP_CLOCK_WRAP)
}
