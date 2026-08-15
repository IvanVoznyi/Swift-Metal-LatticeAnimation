import Foundation

/// How a drawable size becomes a grid.
///
/// This is the part only Swift needs: the shaders are handed the answer in a
/// uniform and never work it out for themselves. The lattice's TOPOLOGY — what a
/// cell holds, how vertices pair — is not here and has no Swift copy; it lives
/// once, in `namespace LatticeTopology` in `LPShaderCommon.h`.
///
/// `Hashing` below is the one exception, and a small one: the per-layer seeds are
/// derived on the CPU, so the same wrapping arithmetic has to exist on this side
/// to produce them.

// ─── The random stream ────────────────────────────────────────────────────

/// The Swift half of `namespace LPHash`. Every operator here is the wrapping
/// form (`&*`, `&+`): the MSL is unsigned integer arithmetic that wraps by
/// definition, and Swift's checked operators would trap on the first hash.
enum Hashing {

    /// PCG-XSH-RR, the 32-bit single-step form, matching `LPHash::pcg32`.
    ///
    /// Integer arithmetic so that it wraps identically in both languages — a
    /// `sin`-based hash would not, its result depending on a transcendental's
    /// precision, which is not the same on the CPU as on the GPU.
    static func pcg32(_ state: UInt32) -> UInt32 {
        let working = state &* 747_796_405 &+ 2_891_336_453
        let word = ((working >> ((working >> 28) &+ 4)) ^ working) &* 277_803_737
        return (word >> 22) ^ word
    }

    static func combine(_ a: UInt32, _ b: UInt32) -> UInt32 {
        pcg32(a ^ pcg32(b))
    }
}

// ─── Cells, vertices and half-edges ───────────────────────────────────────

// ─── Sizing the grid to a drawable ────────────────────────────────────────

/// One layer's grid, in pixels.
struct LatticeLayerGeometry: Equatable {
    var cellPitchPixels: Float
    var latticeColumns: Int
    var latticeRows: Int
    /// Where cell (0, 0)'s top-left corner sits. Negative or zero — the grid
    /// overhangs the viewport so no wire terminates in mid-air at the frame edge.
    var originXPixels: Float
    var originYPixels: Float
    /// This layer's pitch as a multiple of layer 0's, and how bright it is
    /// relative to layer 0.
    var pitchScale: Float
    var radianceScale: Float
    var speedScale: Float
    var keepPeriodSeconds: Float

    var cellCount: Int { latticeColumns * latticeRows }
    var vertexColumns: Int { latticeColumns + 1 }
    var vertexRows: Int { latticeRows + 1 }
    var vertexCount: Int { vertexColumns * vertexRows }
    var halfEdgeCount: Int { cellCount * 2 }
    var spanLengthPixels: Float { cellPitchPixels * Float(2).squareRoot() }
}

/// Everything a drawable size implies. Recomputed on a resize and passed to the
/// build kernels; nothing here changes between frames.
/// Up to eight layers without a heap allocation.
///
/// **`LatticeGeometry` is rebuilt on every frame** — it is a function of the
/// drawable and the density slider, both of which can change between any two —
/// and a Swift `Array` of layers meant a malloc and a free at 120 Hz, plus
/// another for the tuple the topology key was built from. Three allocations a
/// frame is not a measurable cost at this size, but the project's whole
/// discipline is that the frame path allocates nothing, and a claim that is
/// nearly true is worse than one that is not made.
///
/// Eight fixed fields and a subscript. Ugly next to an array, and it is what the
/// language offers before `InlineArray`, which wants a newer Swift than this
/// deployment target allows.
struct LatticeLayerStorage: Equatable {
    private var storage: (LatticeLayerGeometry, LatticeLayerGeometry,
                          LatticeLayerGeometry, LatticeLayerGeometry,
                          LatticeLayerGeometry, LatticeLayerGeometry,
                          LatticeLayerGeometry, LatticeLayerGeometry)
    private(set) var count: Int

    static let capacity = 8

    init() {
        // Any value will do — `count` is what says which slots mean anything —
        // so the cheapest one that satisfies the memberwise initialiser is used.
        let empty = LatticeLayerGeometry(
            cellPitchPixels: 0, latticeColumns: 0, latticeRows: 0,
            originXPixels: 0, originYPixels: 0, pitchScale: 1,
            radianceScale: 1, speedScale: 1, keepPeriodSeconds: 1)
        storage = (empty, empty, empty, empty, empty, empty, empty, empty)
        count = 0
    }

    subscript(index: Int) -> LatticeLayerGeometry {
        get {
            switch index {
            case 0: return storage.0
            case 1: return storage.1
            case 2: return storage.2
            case 3: return storage.3
            case 4: return storage.4
            case 5: return storage.5
            case 6: return storage.6
            default: return storage.7
            }
        }
        set {
            switch index {
            case 0: storage.0 = newValue
            case 1: storage.1 = newValue
            case 2: storage.2 = newValue
            case 3: storage.3 = newValue
            case 4: storage.4 = newValue
            case 5: storage.5 = newValue
            case 6: storage.6 = newValue
            default: storage.7 = newValue
            }
        }
    }

    mutating func append(_ layer: LatticeLayerGeometry) {
        guard count < Self.capacity else { return }
        self[count] = layer
        count += 1
    }

    static func == (a: Self, b: Self) -> Bool {
        guard a.count == b.count else { return false }
        for index in 0..<a.count where a[index] != b[index] { return false }
        return true
    }

    func reduce<T>(_ initial: T, _ combine: (T, LatticeLayerGeometry) -> T) -> T {
        var result = initial
        for index in 0..<count { result = combine(result, self[index]) }
        return result
    }

    var first: LatticeLayerGeometry? { count > 0 ? self[0] : nil }

    /// A `Collection` conformance would give `map`, `enumerated` and the rest for
    /// free, and it would also give an `Iterator` that the optimiser is not
    /// obliged to keep on the stack. These four are what the project actually
    /// calls, they allocate nothing, and each one is three lines.
    func forEachIndexed(_ body: (Int, LatticeLayerGeometry) -> Void) {
        for index in 0..<count { body(index, self[index]) }
    }

    /// The topology key's shape, hashed rather than collected into an array.
    /// Two `UInt32`s per layer mixed into one value — what the key needs is
    /// "did the grid's shape change", and a hash answers that without a heap.
    var shapeHash: UInt64 {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for index in 0..<count {
            for value in [UInt64(self[index].latticeColumns),
                          UInt64(self[index].latticeRows)] {
                hash = (hash ^ value) &* 0x0000_0100_0000_01B3
            }
        }
        return hash
    }
}

struct LatticeGeometry: Equatable {
    /// Coarsest first. Layer 0 carries the measured 397 px pitch at 4K and each
    /// one after it is finer by `LP_LAYER_PITCH_RATIO`.
    var layers: LatticeLayerStorage
    var samplesPerSpan: Int
    var tileColumns: Int
    var tileRows: Int
    /// Layer 0's support radii — the LARGEST, since layer 0 is the coarsest. The
    /// binning kernel uses these for its cheap box pre-reject and scales them per
    /// span for the exact test.
    var spanSupportRadiusPixels: Float
    var cornerSupportRadiusPixels: Float

    var basePitchPixels: Float { layers[0].cellPitchPixels }
    var baseSpanLengthPixels: Float { layers[0].spanLengthPixels }
    var tileCount: Int { tileColumns * tileRows }
}

enum LatticeSpace {
    /// The grid a drawable of this size gets.
    ///
    /// **The pitch scales with the drawable, which is the whole reason the
    /// picture survives a resize.** Dividing the shorter dimension by a constant
    /// means a 4K window gets BIGGER cells rather than more of them, so the
    /// composition at 4K is the composition at 1080p rather than a denser
    /// relative of it — and, incidentally, so the span count, the bin occupancy
    /// and the frame cost are all very nearly resolution-independent.
    ///
    /// The clamps are what happens at an aspect ratio past about 4.5:1, where a
    /// pitch that fine would need more columns than the buffers hold. Widening
    /// the pitch is the graceful failure: the wires get sparser, which looks
    /// deliberate, where overflowing the buffers does not.
    static func geometry(pixelWidth: Int, pixelHeight: Int,
                         density: Float = 1) -> LatticeGeometry {
        let width = Float(max(pixelWidth, 1))
        let height = Float(max(pixelHeight, 1))

        // Layer 0 is the coarsest, so it is the one the measured divisor applies
        // to. The finest layer is the one that can run out of columns, so the
        // clamps below are computed against ITS pitch and then scaled back up.
        let finestRatio = pow(LatticeGrid.layerPitchRatio,
                              Float(LatticeGrid.layerCount - 1))
        // Density divides the pitch, so raising it makes the cells smaller and
        // puts more of them on the board — which is the direction the word
        // points, and the opposite of what dividing the divisor would do.
        var basePitch = min(width, height)
            / (LatticeGrid.pitchDivisor * max(density, 0.1))
        basePitch = max(basePitch, width / Float(LatticeGrid.columnsMaximum - 1) * finestRatio)
        basePitch = max(basePitch, height / Float(LatticeGrid.rowsMaximum - 1) * finestRatio)
        basePitch = max(basePitch, finestRatio)

        // ── ONE origin, shared by every layer ────────────────────────────
        // **This is the alignment bug, and it was a bad one.** Each layer used to
        // centre its own grid — `(width - columns * pitch) / 2` — and since the
        // layers have different pitches and each rounds its own column count up,
        // their origins landed at different sub-cell offsets. Two lattices a
        // fraction of a cell apart do not share vertices, so every line of one
        // cut through the middle of the other's cells, and the picture filled
        // with crossings that belong to no grid at all.
        //
        // Pinning every layer to the SAME point fixes it by construction. The
        // pitches are exact halves of one another, so with a common origin every
        // coarse vertex is also a fine vertex and the grids nest instead of
        // interfering.
        // Built past the frame on every side, so the routes that end early end
        // out of sight. See `LP_LATTICE_OVERHANG_CELLS`.
        let overhang = Float(LatticeGrid.overhangCells) * basePitch
        let originX = (width - (width / basePitch).rounded(.up) * basePitch) * 0.5 - overhang
        let originY = (height - (height / basePitch).rounded(.up) * basePitch) * 0.5 - overhang

        var layers = LatticeLayerStorage()
        for index in 0..<LatticeGrid.layerCount {
            let scale = pow(LatticeGrid.layerPitchRatio, -Float(index))
            let pitch = max(basePitch * scale, 1)
            // Enough cells to cover the viewport FROM THE SHARED ORIGIN, which is
            // at or left of zero, rather than from a centring of this layer's own.
            let reach = Float(LatticeGrid.overhangCells) * basePitch
            let columns = min(Int(((width - originX + reach) / pitch).rounded(.up)) + 1,
                              LatticeGrid.columnsMaximum)
            let rows = min(Int(((height - originY + reach) / pitch).rounded(.up)) + 1,
                           LatticeGrid.rowsMaximum)
            layers.append(LatticeLayerGeometry(
                cellPitchPixels: pitch,
                latticeColumns: columns,
                latticeRows: rows,
                originXPixels: originX,
                originYPixels: originY,
                pitchScale: scale,
                radianceScale: pow(LatticeGrid.layerRadianceFalloff, Float(index)),
                speedScale: pow(LatticeGrid.layerSpeedFalloff, Float(index)),
                keepPeriodSeconds: LatticeGrid.keepPeriodSeconds
                    * pow(LatticeGrid.keepPeriodFalloff, Float(index))))
        }

        // Sampled for the COARSEST span, since that is the longest one and the
        // count is shared. The finer layers are then sampled more densely than
        // they need, which costs threads that are already nearly free.
        let samples = min(max(Int((layers[0].spanLengthPixels
                                   / SpanSampling.spacingPixels).rounded(.up)),
                              SpanSampling.minimumPerSpan),
                          SpanSampling.maximumPerSpan)

        let tileWidth = Float(TileGrid.tileWidth)
        return LatticeGeometry(
            layers: layers,
            samplesPerSpan: samples,
            tileColumns: Int((width / tileWidth).rounded(.up)),
            tileRows: Int((height / tileWidth).rounded(.up)),
            spanSupportRadiusPixels: NeonProfile.supportSigmas
                * NeonProfile.haloSigmaPitch * basePitch,
            cornerSupportRadiusPixels: NeonProfile.supportSigmas
                * NeonProfile.cornerSigmaPitch * basePitch)
    }
}
