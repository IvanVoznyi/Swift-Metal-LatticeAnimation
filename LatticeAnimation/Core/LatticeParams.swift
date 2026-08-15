import Foundation

/// Everything a person can change while the picture is running.
///
/// A plain value type with no reference in it, so the renderer can take a copy
/// under a lock and never touch the main actor's storage again for the rest of
/// the frame.
struct LatticeParams: Equatable {
    /// Which maze. Changing it rebuilds the lattice from scratch, which is a few
    /// hundred microseconds of GPU work and happens between frames.
    var seed: UInt32 = 0x5EED_1A77

    /// The animation clock's rate. Accumulated rather than multiplied into the
    /// elapsed time, so changing it changes what happens NEXT instead of
    /// teleporting every pulse to where it would have been had the new rate
    /// always applied.
    var timeScale: Float = 1

    /// How fine the board is. One is the pitch measured off the reference; two
    /// halves the cell and so quadruples the number of cells on screen.
    var gridDensity: Float = 3.6

    /// How fast the gaps in the board move around. Larger is slower.
    var gridGapScale: Float = 1

    /// What share of the board is missing at any moment, as a fraction rather
    /// than a percentage — the panel shows it as one, the shader wants the other,
    /// and the conversion belongs in the view.
    var gridGapShare: Float = LatticeGrid.gapShareDefault

    /// How many runners of each size are on the board, as four INDEPENDENT
    /// counts. Raising one does not lower another: four times
    /// `RunnerPool.countMaximum` is the pool's capacity, so every combination
    /// fits and nothing is ever clamped against anything else.
    ///
    /// There is deliberately no master population control. One would couple the
    /// four again — the whole point of counts over shares is that they do not
    /// interact.
    var runnerCountTiny: Float = RunnerPool.countTinyDefault
    var runnerCountShort: Float = RunnerPool.countShortDefault
    var runnerCountMedium: Float = RunnerPool.countMediumDefault
    var runnerCountLong: Float = RunnerPool.countLongDefault

    /// The four counts in class order, rounded and clamped as the frame will use
    /// them. The panel's total readout comes from here, so what it shows is what
    /// the GPU is given.
    var runnerCounts: [Int] {
        [runnerCountTiny, runnerCountShort, runnerCountMedium, runnerCountLong]
            .map { min(max(Int($0.rounded()), 0), RunnerPool.countMaximum) }
    }

    var runnerSpeedScale: Float = 1
    var runnerRadianceScale: Float = 1

    /// How far a pulse's hue travels over its own length, as a multiple of the
    /// measured 225 degrees. At zero every pulse is one flat colour, which is a
    /// good way to see how much of the picture the sweep is carrying.
    var hueSweepScale: Float = 1

    var sparkleStrength: Float = Sparkle.strength

    /// A multiplier on the wire's radiance before tone mapping. Not a width — the
    /// profile's sigmas are fractions of the cell pitch and stay there, because a
    /// wire that grew with a slider would stop scaling with the drawable.
    var glowScale: Float = 1

    var exposure: Float = CompositeChain.exposure
    var bloomIntensity: Float = CompositeChain.bloomIntensity
}

/// What the renderer draws, as against what it draws.
struct RenderOptions: Equatable {
    /// Off is not a performance switch, it is a diagnostic: the bloom is what
    /// hides a wire whose profile is wrong, and looking at the raw scene is the
    /// quickest way to find one.
    var bloomEnabled = true
    var aberrationEnabled = true
    /// The defocused bands at the top and bottom of the frame.
    var edgeBlurEnabled = true
}
