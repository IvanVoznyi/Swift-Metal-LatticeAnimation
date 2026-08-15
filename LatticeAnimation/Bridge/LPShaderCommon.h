//
//  LPShaderCommon.h
//  The shader side's shared vocabulary.
//
//  Everything here is Metal-only and the whole file is behind the guard, so
//  Swift importing LPBridge.h never sees a word of it. It holds the pieces that
//  more than one .metal source needs — the hash, the lattice topology, the wire
//  profile, the closed-form pulse, the palette, the background and the tone map —
//  grouped into NAMESPACES that deliberately mirror the Swift namespace enums in
//  Core/Constants.swift.
//
//  MSL is C++14, so these are real `namespace` blocks and not a naming convention
//  with underscores standing in for one. The point of the mirroring is that a
//  formula reads the same at the call site in both languages:
//  `LatticeTopology.pairing(…)` in Swift and `LatticeTopology::pairing(…)` in
//  Metal are the same function. Only the Metal side survives now; where Swift
//  still needs one of these numbers it takes it from the shared header rather
//  than keeping a second copy in step by hand.
//

#ifndef LPShaderCommon_h
#define LPShaderCommon_h

#ifdef __METAL_VERSION__

#include <metal_stdlib>
#include "LPBridge.h"

using namespace metal;

// ─── The random stream ────────────────────────────────────────────────────
// One hash, used for everything. `Hashing` in Swift is the same arithmetic, and
// is kept only for the per-layer seeds the CPU has to derive.
namespace LPHash {

    /// PCG-XSH-RR, the 32-bit single-step form.
    ///
    /// Chosen over the usual shader hash-of-sines because this project's whole
    /// determinism claim rests on it: the same seed has to produce the same maze
    /// on every device and in both languages, and a `sin`-based hash is exact in
    /// neither — its result depends on the precision of the transcendental, which
    /// is not specified to the last bit and is not the same on an M1 as it is in
    /// Swift on the CPU. Integer arithmetic wraps identically everywhere.
    inline uint pcg32(uint state) {
        uint working = state * 747796405u + 2891336453u;
        uint word = ((working >> ((working >> 28u) + 4u)) ^ working) * 277803737u;
        return (word >> 22u) ^ word;
    }

    inline uint combine(uint a, uint b) {
        return pcg32(a ^ pcg32(b));
    }

    inline uint combine(uint a, uint b, uint c) {
        return pcg32(a ^ pcg32(b ^ pcg32(c)));
    }

    inline uint combine(uint a, uint b, uint c, uint d) {
        return pcg32(a ^ pcg32(b ^ pcg32(c ^ pcg32(d))));
    }

    /// A hash to [0, 1).
    ///
    /// Twenty-four bits, not thirty-two. A `float` has a twenty-four bit
    /// significand, so the bottom eight bits of the hash cannot survive the
    /// conversion — taking them anyway means two different hashes land on the
    /// same float and the distribution acquires a stair-step nothing intended.
    inline float unitFloat(uint hash) {
        return float(hash >> 8u) * (1.0 / 16777216.0);
    }

    /// A hash to [centre - spread, centre + spread).
    inline float spreadFloat(uint hash, float centre, float spread) {
        return centre + (unitFloat(hash) * 2.0 - 1.0) * spread;
    }
}

// ─── The lattice ──────────────────────────────────────────────────────────
// Cells, vertices and directed half-edges. See the note at the top of
// LPBridge.h for the conventions; this is the code that follows from them, and
// the only copy of it — the CPU sizes the grid and leaves the topology alone.
namespace LatticeTopology {

    /// What cell `(column, row)` holds. Parity — there is no randomness here.
    ///
    /// **This is a complete square grid rotated 45 degrees, and the derivation is
    /// worth writing down because it is exact rather than approximate.**
    ///
    /// Take a square grid turned a quarter-turn on its corner. Its vertices are
    /// the points of an axis-aligned lattice of spacing `p` at which `column + row`
    /// is EVEN, and its edges join each of those to its four diagonal neighbours.
    /// Look at one axis-aligned cell `(i, j)`: its four corners have parities
    /// `i+j`, `i+j+1`, `i+j+1`, `i+j`. The two that share the cell's own parity are
    /// `(i, j)` and `(i+1, j+1)` — the backslash — and the other two are
    /// `(i+1, j)` and `(i, j+1)` — the forward slash.
    ///
    /// So a rotated checkerboard is exactly one diagonal per cell, chosen by
    /// parity. Every cell holds one, no cell is empty, and the result is a regular
    /// mesh of diamonds whose sides are shared between neighbours: a segment
    /// connects one cell to the next and there are no loose ends anywhere.
    ///
    /// The seed no longer reaches this. Where the maze used to be random, the GRID
    /// is not — what varies with the seed now is which paths the light takes
    /// through it, which is `pairing`'s business and not this function's.
    inline uint cellState(uint column, uint row) {
        return ((column + row) & 1u) == 0u ? LPCellBackward : LPCellForward;
    }

    inline uint cellIndex(uint column, uint row, uint columns) {
        return row * columns + column;
    }

    /// A cell's diagonal, in VERTEX coordinates. `endpoint` is 0 or 1.
    ///
    /// Forward `/` runs from the cell's bottom-left corner to its top-right;
    /// backward `\` from its top-left to its bottom-right. +Y is down, so
    /// "bottom-left" is `(column, row + 1)`.
    inline uint2 endpointVertex(uint state, uint column, uint row, uint endpoint) {
        if (state == LPCellForward) {
            return endpoint == 0u ? uint2(column, row + 1u) : uint2(column + 1u, row);
        }
        return endpoint == 0u ? uint2(column, row) : uint2(column + 1u, row + 1u);
    }

    /// The directed half-edge that walks cell `cell` and ARRIVES at its endpoint
    /// `endpoint`. Every walk in this project is a sequence of these.
    inline uint halfEdge(uint cell, uint endpoint) { return cell * 2u + endpoint; }
    inline uint halfEdgeCell(uint directed) { return directed >> 1u; }
    inline uint halfEdgeEndpoint(uint directed) { return directed & 1u; }
    /// The same edge walked the other way.
    inline uint halfEdgeReversed(uint directed) { return directed ^ 1u; }

    /// The four slots around a vertex, anticlockwise from the top left:
    ///
    ///     0 = NW, the `\` of the cell above-left, arriving at endpoint 1
    ///     1 = NE, the `/` of the cell above,      arriving at endpoint 0
    ///     2 = SW, the `/` of the cell left,       arriving at endpoint 1
    ///     3 = SE, the `\` of this cell,           arriving at endpoint 0
    ///
    /// NW and SE lie on one straight line, NE and SW on the other. That is the
    /// only fact the pairing below actually uses, and it is why the slots are
    /// numbered this way rather than clockwise.
    inline bool slotCell(uint slot, uint2 node, uint columns, uint rows,
                         thread uint &column, thread uint &row,
                         thread uint &wantedState, thread uint &endpoint) {
        int cx = int(node.x);
        int cy = int(node.y);
        int ox = (slot == 0u || slot == 2u) ? cx - 1 : cx;
        int oy = (slot == 0u || slot == 1u) ? cy - 1 : cy;
        if (ox < 0 || oy < 0 || ox >= int(columns) || oy >= int(rows)) { return false; }
        column = uint(ox);
        row = uint(oy);
        wantedState = (slot == 1u || slot == 2u) ? LPCellForward : LPCellBackward;
        endpoint = (slot == 0u || slot == 2u) ? 1u : 0u;
        return true;
    }

    /// Whether two of a vertex's four slots continue in a straight line through
    /// it — that is, whether pairing them leaves the wire running on rather than
    /// turning a corner.
    inline bool isStraightPair(uint slot, uint otherSlot) {
        uint low = min(slot, otherSlot);
        uint high = max(slot, otherSlot);
        return (low == 0u && high == 3u) || (low == 1u && high == 2u);
    }

    /// Which slots lie on the backslash line through a vertex, and which on the
    /// forward one. Slots 0 (NW) and 3 (SE) are the backslash; 1 (NE) and 2 (SW)
    /// are the forward slash.
    inline uint2 straightPair(bool backslash) {
        return backslash ? uint2(0u, 3u) : uint2(1u, 2u);
    }

    /// Link the wires meeting at a vertex into routes, and pair them.
    ///
    /// Returns the partner nibbles in the low sixteen bits — one per slot, the
    /// slot it is paired with or 0xF for none — and the linked mask in bits 16..19.
    ///
    /// **A vertex matches ALL four of its wires, into two pairs.** An earlier
    /// version linked only two and dropped the rest, which did keep routes from
    /// ever meeting — but it also put only a third of the board on a route at all,
    /// so six runners piled onto the same two or three cells instead of spreading
    /// out. On a complete checkerboard whose junctions are meant to connect, two
    /// routes sharing a junction is not a defect; it is what a network is. Every
    /// edge now belongs to exactly one route and the whole board carries traffic.
    ///
    /// Each route is still a SIMPLE path — it never revisits an edge — because the
    /// pairing is a perfect matching: every wire has exactly one partner, so a
    /// walk has exactly one way onward and one way back.
    ///
    /// ── How a route gets to be long ──────────────────────────────────────
    ///
    /// Deciding the pairing by a hash of the VERTEX gives routes about two cells
    /// long, because the next vertex re-rolls and usually disagrees. So every
    /// diagonal line carries a PRIORITY hashed from the line's own index —
    /// `row - column` names a backslash line, `row + column` a forward one, both
    /// constant along their length. Where two lines cross, the higher priority is
    /// the one that runs straight through.
    ///
    /// `straightRunBias` then sets the mean run at about `1 / (1 - bias)` cells,
    /// and the rest of the time the vertex sends both families round a corner —
    /// which is where the turns come from.
    inline uint pairing(uint seed, uint2 node, uint presentMask,
                        float straightRunBias) {
        uint present = popcount(presentMask);
        if (present == 0u) { return 0xFFFFu; }
        if (present == 1u) { return 0xFFFFu | (presentMask << 16u); }

        // A backslash line is constant in `row - column`, a forward one in
        // `row + column`. Offset so the subtraction cannot go negative.
        uint backLine = uint(int(node.y) - int(node.x) + 4096);
        uint forwardLine = node.y + node.x;
        uint backPriority = LPHash::combine(seed ^ 0x3C6EF372u, backLine);
        uint forwardPriority = LPHash::combine(seed ^ 0xA54FF53Au, forwardLine);

        uint chooser = LPHash::combine(seed ^ 0x85EBCA6Bu, node.x, node.y);
        uint2 first, second;
        if (LPHash::unitFloat(chooser) < straightRunBias) {
            // Both families run straight through. The priority decides which of
            // them is the one a long route follows when the OTHER later turns.
            bool backLeads = backPriority > forwardPriority;
            first = straightPair(backLeads);
            second = straightPair(!backLeads);
        } else {
            // Both families turn. Two ways to do that; the vertex picks one,
            // because a corner is a property of the point and not of either line.
            if ((LPHash::pcg32(chooser) & 1u) == 0u) {
                first = uint2(0u, 1u); second = uint2(2u, 3u);
            } else {
                first = uint2(0u, 2u); second = uint2(1u, 3u);
            }
        }

        // Only pair what is actually there. A wire whose partner fell off the edge
        // of the grid is still drawn and still on a route — that route simply ends
        // here, which is what the frame boundary should look like.
        uint result = 0xFFFFu;
        uint2 pairs[2] = { first, second };
        for (uint i = 0u; i < 2u; ++i) {
            uint a = pairs[i].x, b = pairs[i].y;
            uint both = (1u << a) | (1u << b);
            if ((presentMask & both) != both) { continue; }
            result &= ~(0xFu << (a * 4u));
            result &= ~(0xFu << (b * 4u));
            result |= (b << (a * 4u)) | (a << (b * 4u));
        }
        return result | (presentMask << 16u);
    }

    inline uint partnerSlot(uint pairing, uint slot) {
        return (pairing >> (slot * 4u)) & 0xFu;
    }

    /// Which slots this vertex kept. At most two bits are ever set.
    inline uint selectedMask(uint pairing) {
        return (pairing >> 16u) & 0xFu;
    }
}

// ─── The wire ─────────────────────────────────────────────────────────────
namespace LPNeon {

    /// A tight core inside a wide faint halo. See the note in LPBridge.h for why
    /// one Gaussian will not do.
    ///
    /// Takes the SQUARED distance, because that is what the caller already has —
    /// the capsule test produces it, and taking a square root only to square it
    /// again inside an exponent is the kind of arithmetic that is free to write
    /// and not free to run eleven million times a frame.
    inline float profile(float distanceSquared, float inverseTwoCoreSigmaSquared,
                         float inverseTwoHaloSigmaSquared, float haloWeight) {
        return exp(-distanceSquared * inverseTwoCoreSigmaSquared)
             + haloWeight * exp(-distanceSquared * inverseTwoHaloSigmaSquared);
    }

    /// d/dd of `profile`, with respect to the DISTANCE and not its square.
    ///
    /// Used only by the chromatic aberration, which magnifies the wire per
    /// channel and needs `profile(d ± delta)` for two sub-pixel deltas. Expanding
    /// to first order costs one multiply-add per channel where evaluating the
    /// profile again would cost two more `exp`s, and at this call rate that is the
    /// difference between the effect being free and being the most expensive thing
    /// in the kernel.
    ///
    /// It agrees with a finite difference of `profile`, which matters because a
    /// sign error or a dropped factor of two here produces a picture that is
    /// wrong in a way no one would spot by reading it.
    inline float profileDerivative(float distance, float distanceSquared,
                                   float inverseTwoCoreSigmaSquared,
                                   float inverseTwoHaloSigmaSquared, float haloWeight) {
        return -2.0 * distance
             * (inverseTwoCoreSigmaSquared * exp(-distanceSquared * inverseTwoCoreSigmaSquared)
              + haloWeight * inverseTwoHaloSigmaSquared
                * exp(-distanceSquared * inverseTwoHaloSigmaSquared));
    }

    /// Where along a segment the closest point to `point` is, clamped to the
    /// segment — the capsule parameter. Returns the parameter; the caller wants it
    /// anyway to find the arc position, so it is not hidden inside a distance
    /// function.
    inline float closestParameter(float2 point, float2 start, float2 end) {
        float2 span = end - start;
        float lengthSquared = max(dot(span, span), 1e-6);
        return saturate(dot(point - start, span) / lengthSquared);
    }
}

// ─── The runners ──────────────────────────────────────────────────────────
namespace LPRunner {

    /// **Nothing is stored between frames.** Everything below is recomputed from
    /// the clock every time it is wanted, which is what makes a render at
    /// t = 3 s draw exactly what the live app draws three seconds in, with no
    /// state to arrive at first and no dependence on how the frames before it
    /// were paced. The pool is a pool of INDICES, not of records: runner 412 is
    /// not an object that persists, it is a number that a hash turns into a
    /// runner.
    ///
    /// What a runner IS, as a record, is `LPRunnerJourney` in `LPBridge.h`: a
    /// start, an end, a length and how far along it is. The walk writes one per
    /// runner per frame and nothing in the render path reads it back — it is a
    /// view of the derivation, not a store the derivation depends on.

    /// Which of the four sizes runner `runnerIndex` is.
    /// 0 extra-short, 1 short, 2 medium, 3 long.
    ///
    /// **Partitioned by INDEX against cumulative COUNTS.** It used to be a hash
    /// of the life, which was the right answer while every class shared one
    /// lifetime range. Two things broke that. A per-class journey means the size
    /// decides the life and the life decides the generation, so a size drawn from
    /// the generation's hash would be defining itself. And the counts are now
    /// independent per class, which a normalised hash cannot express at all.
    ///
    /// Partitioning is also exact: ask for sixty-five long runners and there are
    /// sixty-five, at every instant, rather than a binomial cloud around the
    /// figure. Runner 412 is an anonymous number; nothing on screen can tell that
    /// it is always the same class.
    inline uint sizeClass(uint runnerIndex, uint3 cumulativeCounts) {
        if (runnerIndex < cumulativeCounts.x) { return 0u; }
        if (runnerIndex < cumulativeCounts.y) { return 1u; }
        return runnerIndex < cumulativeCounts.z ? 2u : 3u;
    }

    /// Travel rate in span lengths per second, before the speed control.
    ///
    /// **Keyed on the runner's identity, not on its life.** The journey below is
    /// a distance and the duration of a life is that distance over this speed, so
    /// a speed that re-rolled per life would make the life's length depend on a
    /// draw that the life's own index selects. Fixed per runner, it does not —
    /// and a runner keeping its pace across respawns is invisible anyway, since
    /// it is somewhere else entirely by then.
    ///
    /// The spread is a fifth of the mean, which is what makes the motion read as
    /// harmonic: neighbours travel together rather than each at its own arbitrary
    /// rate. The variety comes from the one per cent that run three times faster.
    inline float speedSpansPerSecond(uint identity) {
        float speed = max(LPHash::spreadFloat(LPHash::combine(identity, 0xF00Du),
                                              LP_RUNNER_SPEED_SPANS_MEAN,
                                              LP_RUNNER_SPEED_SPANS_SPREAD),
                          0.2);
        if (LPHash::unitFloat(LPHash::combine(identity, 0xFA57u)) * 100.0
            < LP_RUNNER_FAST_SHARE) {
            speed *= LP_RUNNER_FAST_SPEEDUP;
        }
        return speed;
    }

    /// How far apart this runner's start and end points are, in span lengths.
    ///
    /// Drawn per runner rather than per journey, which is what keeps the pace
    /// harmonic — see the note in `LPBridge.h`. The two small classes get the
    /// longer journeys.
    inline float journeySpans(uint identity, uint size) {
        float low = size <= 1u ? float(LP_RUNNER_SMALL_JOURNEY_SPANS_MIN)
                               : float(LP_RUNNER_JOURNEY_SPANS_MIN);
        float high = size <= 1u ? float(LP_RUNNER_SMALL_JOURNEY_SPANS_MAX)
                                : float(LP_RUNNER_JOURNEY_SPANS_MAX);
        return mix(low, high, LPHash::unitFloat(LPHash::combine(identity, 0x11FEu)));
    }

    /// The longest dash this class can draw, in span lengths. What the journey's
    /// duration has to allow for beyond the journey itself, because the tail has
    /// to reach the end point too.
    /// The longest a class's polyline can be, in pixels.
    inline float dashLengthMaximum(uint size) {
        return size == 0u ? float(LP_RUNNER_LENGTH_TINY_MAX)
             : size == 1u ? float(LP_RUNNER_LENGTH_SHORT_MAX)
             : size == 2u ? float(LP_RUNNER_LENGTH_MEDIUM_MAX)
                          : float(LP_RUNNER_LENGTH_LONG_MAX);
    }

    /// This runner's polyline length, in pixels. Static for the journey — it is
    /// keyed on `root`, which only changes when the generation does.
    inline float dashLengthPixels(uint root, uint size) {
        float low = size == 0u ? float(LP_RUNNER_LENGTH_TINY_MIN)
                  : size == 1u ? float(LP_RUNNER_LENGTH_SHORT_MIN)
                  : size == 2u ? float(LP_RUNNER_LENGTH_MEDIUM_MIN)
                               : float(LP_RUNNER_LENGTH_LONG_MIN);
        return mix(low, dashLengthMaximum(size),
                   LPHash::unitFloat(LPHash::combine(root, 5u)));
    }

    /// Smoothstep's fifth-order sibling: `6t^5 - 15t^4 + 10t^3`. Its SECOND
    /// derivative vanishes at both ends as well as its first, so a retraction
    /// built from it begins and ends without a corner.
    inline float smootherstep01(float t) {
        float x = saturate(t);
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0);
    }

    /// How long the dash takes to retract into its end point, in seconds.
    ///
    /// Keyed on identity and the class MAXIMUM rather than on this journey's own
    /// dash, because the period below has to allow for it and the period may not
    /// depend on a per-journey draw. A runner whose dash came out shorter than
    /// its class maximum simply retracts more gently, which is not a defect.
    /// How long a runner takes to retract into its end point.
    ///
    /// Was a span count over a span speed; the length is pixels now, so it is a
    /// pixel count over a pixel speed. `spanPixels` is passed in rather than
    /// looked up because this is called from the generation arithmetic, which
    /// runs before any geometry is in hand.
    inline float shrinkSeconds(uint identity, uint size, float spanPixels) {
        float speed = max(speedSpansPerSecond(identity) * max(spanPixels, 1.0), 1.0);
        return max(dashLengthMaximum(size) / speed,
                   float(LP_RUNNER_SHRINK_SECONDS_MIN));
    }

    /// How long one journey takes, start to end and the tail after it.
    ///
    /// **Derived from what the runner IS, never from the route it happens to be
    /// on — and that ordering is what puts a runner on every route.** The chain
    /// is: identity gives the period, the period names the generation, the
    /// generation draws the route. Nothing feeds backwards, so the route is free
    /// to be re-drawn on every journey.
    ///
    /// Making the period follow the route instead was tried and it is where the
    /// dark regions came from. Then the route had to be settled before the
    /// generation, which meant either searching for one long enough — sixteen
    /// routes of sixty-five qualified — or fixing it per runner, which left any
    /// route nobody drew dark forever.
    ///
    /// The cost of this ordering is that a route shorter than the drawn journey
    /// clamps it, and the runner arrives before its period is up. It waits out
    /// the remainder at zero length, which is invisible but is population paid
    /// for and not seen.
    /// How long one journey lasts, start to dissolved.
    ///
    /// `spanPixels` arrives here because the runner's LENGTH is now measured in
    /// pixels rather than in spans, and the time it takes to retract that length
    /// is the length over a speed — so the clock that decides when a journey ends
    /// cannot be computed without knowing how big a cell is on screen.
    inline float journeySeconds(uint identity, uint size, float spanPixels) {
        return journeySpans(identity, size) * LP_RUNNER_PATH_SLACK
             / max(speedSpansPerSecond(identity), 0.01)
             + shrinkSeconds(identity, size, spanPixels);
    }

    /// Which journey this runner is on now, and when it began.
    ///
    /// The phase offset is what stops the whole pool setting off together.
    inline int currentGeneration(uint identity, uint size, float timeSeconds,
                                 float spanPixels) {
        float offset = LPHash::unitFloat(LPHash::pcg32(identity));
        return int(floor(timeSeconds / journeySeconds(identity, size, spanPixels)
                         + offset));
    }

    inline float journeyStartSeconds(uint identity, uint size, int generation,
                                     float spanPixels) {
        float offset = LPHash::unitFloat(LPHash::pcg32(identity));
        return (float(generation) - offset) * journeySeconds(identity, size, spanPixels);
    }

    /// How far along its path the runner has come, in pixels.
    ///
    /// **Constant velocity, with nothing in it that can stop.** There was a
    /// move-and-dwell cycle here and it is what "the runner appears, sticks, then
    /// starts moving" was — a pause in mid-journey reads as a stutter rather than
    /// as a rest, because nothing on screen explains why the light stopped.
    ///
    /// The head is this clamped to the journey and the tail is this less a dash
    /// length, clamped the same way; both are only meaningful because the
    /// quantity is monotone, which a straight line trivially is.
    inline float travelled(float speed, float age) {
        return speed * max(age, 0.0);
    }

    /// The seed for everything drawn fresh at each respawn.
    ///
    /// The generation is masked rather than cast straight: it only ever feeds a
    /// hash, and twenty-four bits of it is a quarter of a million lives — long
    /// past the clock wrap — while a bare `uint(int(...))` of a negative
    /// generation would be an enormous number that happens to work and would stop
    /// working the day the clock started somewhere else.
    inline uint journeyRoot(uint seed, uint runnerIndex, int generation) {
        return LPHash::combine(seed ^ 0x165667B1u, runnerIndex,
                               uint(generation & 0x00FFFFFF));
    }



    /// How bright a dash is `behind` pixels back from its own head.
    ///
    /// **Takes the offset, not the runner.** Once a runner can detour, the
    /// distance from a sample to a head is no longer a subtraction of two arc
    /// positions on one route — the two may be on different routes entirely, and
    /// working it out is the caller's job. What is left here is the SHAPE of the
    /// dash, which is the part worth having in one place.
    ///
    /// A bright point at the leading end plus a body that ramps up at the tail
    /// and down at the head. `LP_RUNNER_END_SOFTNESS` is a fraction of the dash,
    /// so a long runner gets a proportionally longer ramp and a short one stays
    /// crisp; the pixel floor keeps the shortest dashes from aliasing.
    inline float dashBrightness(float behind, float dashLengthPixels,
                                float spanLengthPixels) {
        if (dashLengthPixels <= 0.0 || behind < 0.0) { return 0.0; }

        if (behind > dashLengthPixels) { return 0.0; }

        float soft = max(dashLengthPixels * LP_RUNNER_END_SOFTNESS, 2.0);
        float body = LP_TRAIL_LEVEL
                   * smoothstep(0.0, soft, behind)
                   * smoothstep(0.0, soft, dashLengthPixels - behind);

        float headSigma = max(LP_RUNNER_HEAD_SIGMA_SPANS * spanLengthPixels, 1.0);
        float headOffset = behind / headSigma;
        return exp(-0.5 * headOffset * headOffset) + body;
    }

    /// The junction burst, `behind` pixels back from the head.
    ///
    /// A Gaussian in how far the head has travelled PAST the junction — not in
    /// time, which is what keeps it closed-form. As the head moves on the flare
    /// decays by itself, and a slow runner's flare lasts proportionally longer.
    inline float cornerFlare(float behind, float spanLengthPixels) {
        if (behind < 0.0) { return 0.0; }
        float sigma = max(LP_CORNER_FLARE_SIGMA_SPANS * spanLengthPixels, 1.0);
        float offset = behind / sigma;
        if (offset > 3.0) { return 0.0; }
        return LP_CORNER_FLARE_BOOST * exp(-0.5 * offset * offset);
    }

    /// The fine speckle along a lit wire, as a multiplier on the envelope.
    inline float sparkle(float arcPixels, float cellPitchPixels, float strength) {
        float cycles = arcPixels / max(cellPitchPixels, 1.0) * LP_SPARKLE_FREQUENCY;
        float wave = 0.5 + 0.5 * sin(cycles);
        return 1.0 + strength * pow(wave, LP_SPARKLE_SHARPNESS);
    }
}

// ─── Which wires are drawn, right now ─────────────────────────────────────
// ─── Where a journey is going ─────────────────────────────────────────────
// The end point of a journey, and the wire a cell sits on. Shared because two
// places derive them: the walk, which steers towards the destination, and the
// diagnostic overlay, which draws it. The overlay recomputing it from the same
// hashes rather than reading a position the walk stored is the whole point of
// the overlay — see the note at the top of `LPMarkers.metal`.
namespace LPJourney {
    /// Which span index a cell's diagonal was given.
    ///
    /// Through the occupancy scan, exactly as `kernel_walk_paths` does it — a
    /// span is numbered by its CELL and not by walk order, which is what lets a
    /// runner that arrived from the side ask about a cell it was never routed
    /// onto.
    inline uint spanOfCell(device const uint *spanScan, uint cell) {
        return spanScan[cell * 2u];
    }

    /// The band of cells that is actually on screen, widened by a margin.
    ///
    /// The lattice is built well past the frame — see `LP_LATTICE_OVERHANG_CELLS`
    /// — so most of it is never seen. Cell `c` sits at `origin + c * pitch`, and
    /// inverting that gives the columns and rows the viewport covers. The margin
    /// widens it by a few cells so a runner can enter and leave the frame instead
    /// of every journey beginning and ending inside it.
    struct Window {
        uint lowColumn, highColumn, lowRow, highRow;
        uint columns() const { return highColumn - lowColumn + 1u; }
        uint rows() const { return highRow - lowRow + 1u; }
    };

    inline Window visibleWindow(constant LPIlluminationUniforms &uniforms) {
        float pitch = max(uniforms.cellPitchPixels, 1.0);
        float margin = float(LP_RUNNER_VISIBLE_MARGIN_CELLS);
        float lowColumn = (0.0 - uniforms.latticeOriginXPixels) / pitch - margin;
        float highColumn = (uniforms.viewportWidthPixels
                            - uniforms.latticeOriginXPixels) / pitch + margin;
        float lowRow = (0.0 - uniforms.latticeOriginYPixels) / pitch - margin;
        float highRow = (uniforms.viewportHeightPixels
                         - uniforms.latticeOriginYPixels) / pitch + margin;

        Window window;
        window.lowColumn = uint(clamp(floor(lowColumn), 0.0,
                                      float(uniforms.latticeColumns - 1u)));
        window.highColumn = uint(clamp(ceil(highColumn), float(window.lowColumn),
                                       float(uniforms.latticeColumns - 1u)));
        window.lowRow = uint(clamp(floor(lowRow), 0.0,
                                   float(uniforms.latticeRows - 1u)));
        window.highRow = uint(clamp(ceil(highRow), float(window.lowRow),
                                    float(uniforms.latticeRows - 1u)));
        return window;
    }

    /// Where a runner starts: a cell inside the visible window.
    ///
    /// Drawn from the window rather than from the whole lattice for the same
    /// reason the destination is — three quarters of the lattice is off screen,
    /// so three quarters of a uniformly placed population was spawning where it
    /// could not be watched.
    inline uint startCell(uint root, LPJourney::Window window, uint columns) {
        uint column = window.lowColumn + LPHash::combine(root, 9u) % window.columns();
        uint row = window.lowRow + LPHash::combine(root, 10u) % window.rows();
        return row * columns + column;
    }

    /// Where a journey is going: the k-th cell of the WINDOW outside the block
    /// around the start, chosen uniformly among exactly those cells.
    ///
    /// **Counted, not retried, and that is the difference that matters.** Drawing
    /// a cell and rejecting it if it fell too near the start is only ever
    /// probabilistic: it needs an unbounded loop to be correct, and a bounded one
    /// falls back to something arbitrary. Here the excluded block is a rectangle,
    /// the number of cells outside it is arithmetic, and a single hash chooses
    /// among that count. A near destination is not improbable; it is not in the
    /// set being drawn from.
    ///
    /// The excluded block is a CHEBYSHEV square — every cell within `radius`
    /// steps in x and in y, which is the neighbourhood as the lattice actually
    /// moves, diagonals included — clipped to the window. The radius is a share
    /// of the WINDOW's longer side, not the lattice's, because the window is what
    /// anyone is looking at.
    ///
    /// The map from an index to a cell splits the window into three bands: the
    /// rows above the block, the rows it passes through, and the rows below. Full
    /// rows contribute the window's width; the rows through the block contribute
    /// that minus the block's width, and inside those the index steps over the
    /// block once it is past its left edge. Exact rather than nearly uniform, and
    /// It was checked index by index against a brute-force enumeration of the
    /// same set: counting and indexing agree with listing and filtering.
    inline uint2 destination(uint root, uint2 start, LPJourney::Window window) {
        int radius = int(round(float(LP_RUNNER_START_EXCLUSION_SHARE)
                               * float(max(window.columns(), window.rows()))));
        int lowColumn = max(int(start.x) - radius, int(window.lowColumn));
        int highColumn = min(int(start.x) + radius, int(window.highColumn));
        int lowRow = max(int(start.y) - radius, int(window.lowRow));
        int highRow = min(int(start.y) + radius, int(window.highRow));

        uint blockWidth = uint(highColumn - lowColumn + 1);
        uint blockRows = uint(highRow - lowRow + 1);
        uint perBlockedRow = window.columns() - blockWidth;

        uint above = uint(lowRow - int(window.lowRow)) * window.columns();
        uint through = blockRows * perBlockedRow;
        uint below = uint(int(window.highRow) - highRow) * window.columns();
        uint valid = above + through + below;

        // The block swallowed the window, which needs a radius wider than the
        // frame. The window's far corner is the best that is left.
        if (valid == 0u) {
            bool leftward = start.x * 2u > window.lowColumn + window.highColumn;
            bool upward = start.y * 2u > window.lowRow + window.highRow;
            return uint2(leftward ? window.lowColumn : window.highColumn,
                         upward ? window.lowRow : window.highRow);
        }

        uint index = LPHash::combine(root, 21u) % valid;
        if (index < above) {
            return uint2(window.lowColumn + index % window.columns(),
                         window.lowRow + index / window.columns());
        }
        index -= above;
        if (index < through) {
            uint row = index / perBlockedRow;
            uint column = index - row * perBlockedRow;
            uint absolute = window.lowColumn + column;
            // Past the block's left edge, step over it.
            if (absolute >= uint(lowColumn)) { absolute += blockWidth; }
            return uint2(absolute, uint(lowRow) + row);
        }
        index -= through;
        return uint2(window.lowColumn + index % window.columns(),
                     uint(highRow + 1) + index / window.columns());
    }

}

namespace LPKeep {

    /// An edge's visibility, in [0, 1].
    ///
    /// A slow cycle per edge: drawn for `LP_KEEP_DUTY` of its period, dark for the
    /// rest, with a fade of `LP_KEEP_FADE_SECONDS` at each end so nothing pops.
    /// The phase is hashed from the span index, so neighbours turn over
    /// independently and the coverage stays flat while the ARRANGEMENT changes —
    /// which is what the reference does.
    ///
    /// Closed-form in the clock, like everything else here, so it costs a
    /// headless render nothing.
    inline float weight(uint seed, uint spanIndex, float timeSeconds,
                        float periodSeconds, float duty, float fadeSeconds) {
        float period = max(periodSeconds, 1.0);
        float offset = LPHash::unitFloat(LPHash::combine(seed ^ 0x7F4A7C15u, spanIndex));
        float phase = fract(timeSeconds / period + offset) * period;

        float litFor = period * duty;
        float fade = min(fadeSeconds, litFor * 0.49);
        if (phase >= litFor) { return 0.0; }
        return smoothstep(0.0, fade, phase)
             * (1.0 - smoothstep(litFor - fade, litFor, phase));
    }
}

// ─── The palette ──────────────────────────────────────────────────────────
// Hue is an angle in DEGREES everywhere. `PaletteMapping` in Swift is the same
// arithmetic, and both the agreement and the measured anchor were checked
// sequence.
namespace LPPalette {

    /// The four-corner hue field, blended as unit vectors.
    ///
    /// **Never lerp hue angles.** Halfway between 350 and 20 degrees is 5; a
    /// linear blend of the numbers says 185, which is the opposite colour, and the
    /// seam it produces runs right through the middle of the frame. Turning each
    /// corner into a unit vector, blending those, and reading the result back with
    /// `atan2` takes the short way round by construction.
    /// MSL has no `radians()` or `degrees()` — those are GLSL — so the two
    /// conversions are written out. Named rather than inlined as `* 0.0174533`,
    /// because a bare magic constant in the middle of a hue blend is exactly the
    /// kind of thing that gets "simplified" into the wrong one.
    constant float degreesToRadians = M_PI_F / 180.0;
    constant float radiansToDegrees = 180.0 / M_PI_F;

    inline float2 unitVector(float hueDegrees) {
        float angle = hueDegrees * degreesToRadians;
        return float2(cos(angle), sin(angle));
    }

    inline float regionHueDegrees(float2 uv) {
        float2 top = mix(unitVector(LP_REGION_HUE_TOP_LEFT),
                         unitVector(LP_REGION_HUE_TOP_RIGHT), uv.x);
        float2 bottom = mix(unitVector(LP_REGION_HUE_BOTTOM_LEFT),
                            unitVector(LP_REGION_HUE_BOTTOM_RIGHT), uv.x);
        float2 blended = mix(top, bottom, uv.y);
        return atan2(blended.y, blended.x) * radiansToDegrees;
    }

    /// The hue at a point along a pulse. `behind` is the same [0, 1] the envelope
    /// takes.
    ///
    /// The region sets where the sweep BEGINS and the sweep is relative to it,
    /// which is what lets the temporal average stay regionally coloured while a
    /// single span still runs the whole rainbow as a pulse crosses it. Adding the
    /// two absolute hues instead would wash both out.
    inline float hueAtArc(float regionHueDegrees, float runnerHueOffsetDegrees,
                          float behind, float sweepScale) {
        return regionHueDegrees + runnerHueOffsetDegrees
             + (behind - LP_HUE_SWEEP_LEAD) * LP_HUE_SWEEP * sweepScale;
    }

    /// Hue in degrees to the palette texture's coordinate.
    inline float coordinate(float hueDegrees) {
        return fract(hueDegrees * (1.0 / 360.0));
    }
}

// ─── The background ───────────────────────────────────────────────────────
namespace LPBackground {

    /// 0xRRGGBB to an sRGB triple in [0, 1].
    inline float3 decodeHex(uint hex) {
        return float3(float((hex >> 16u) & 0xFFu),
                      float((hex >> 8u) & 0xFFu),
                      float(hex & 0xFFu)) * (1.0 / 255.0);
    }

    /// The real sRGB transfer function, piecewise, not a 2.2 power.
    ///
    /// The difference lives entirely in the bottom few percent, which is exactly
    /// where this picture lives: the four corners are all under code value 0x31,
    /// and a gamma approximation there is wrong by enough to change which corner
    /// reads as brightest.
    inline float3 srgbToLinear(float3 encoded) {
        float3 low = encoded * (1.0 / 12.92);
        float3 high = pow((encoded + 0.055) * (1.0 / 1.055), float3(2.4));
        return select(high, low, encoded <= 0.04045);
    }

    /// The four measured corners, bilinear, in LINEAR radiance.
    inline float3 fourCorner(float2 uv) {
        float3 topLeft = srgbToLinear(decodeHex(LP_BACKGROUND_TOP_LEFT));
        float3 topRight = srgbToLinear(decodeHex(LP_BACKGROUND_TOP_RIGHT));
        float3 bottomLeft = srgbToLinear(decodeHex(LP_BACKGROUND_BOTTOM_LEFT));
        float3 bottomRight = srgbToLinear(decodeHex(LP_BACKGROUND_BOTTOM_RIGHT));
        return mix(mix(topLeft, topRight, uv.x), mix(bottomLeft, bottomRight, uv.x), uv.y);
    }
}

// ─── The composite ────────────────────────────────────────────────────────
namespace BloomChain {

    /// Soft-knee threshold. Everything under the knee contributes nothing, and the
    /// transition is quadratic so a wire drifting across it does not pop.
    inline float3 prefilter(float3 colour, float knee) {
        float brightest = max(colour.r, max(colour.g, colour.b));
        float soft = clamp(brightest - knee + knee * 0.5, 0.0, knee);
        soft = soft * soft / max(4.0 * knee * 0.5, 1e-4);
        float contribution = max(soft, brightest - knee) / max(brightest, 1e-4);
        return colour * contribution;
    }
}

namespace ToneMapping {

    /// The ACES fitted curve, Narkowicz's form.
    inline float3 acesFilmic(float3 colour) {
        const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
        return saturate((colour * (a * colour + b)) / (colour * (c * colour + d) + e));
    }

    /// The exact inverse of `acesFilmic`, for values below its asymptote.
    ///
    /// **The background needs this and the wires do not, and the difference is
    /// what the four measured hex values actually are.** They were sampled off a
    /// heavily blurred frame of the reference — which is to say off a finished,
    /// tone-mapped, sRGB-encoded picture. Feeding them in as scene radiance and
    /// then tone mapping puts them through the curve a SECOND time, and ACES lifts
    /// the bottom of its range hard: `#20312E` comes out at around `#4A5F58`, and
    /// the whole picture reads as though it were shot through fog.
    ///
    /// So the background is pushed backwards through the curve first, and arrives
    /// at the drawable as the number that was measured. The wires are real
    /// radiance and go forwards through it once, as they should.
    ///
    /// The curve is `y = x(ax + b) / (x(cx + d) + e)`, so inverting it is a
    /// quadratic: `(yc - a)x^2 + (yd - b)x + ye = 0`. Below the asymptote the
    /// leading coefficient is negative and the discriminant is positive, and the
    /// root wanted is the one that comes out non-negative.
    inline float3 inverseAcesFilmic(float3 colour) {
        const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
        float3 y = clamp(colour, 0.0, 0.99);
        float3 quadratic = y * c - a;
        float3 linear = y * d - b;
        float3 constantTerm = y * e;
        float3 discriminant = max(linear * linear - 4.0 * quadratic * constantTerm, 0.0);
        return max((-linear - sqrt(discriminant)) / (2.0 * quadratic), 0.0);
    }

    inline float3 applySaturation(float3 colour, float amount) {
        float luminance = dot(colour, float3(0.2126, 0.7152, 0.0722));
        return max(mix(float3(luminance), colour, amount), 0.0);
    }

    inline float3 encodeSRGB(float3 linearColour) {
        float3 clamped = saturate(linearColour);
        float3 low = clamped * 12.92;
        float3 high = 1.055 * pow(clamped, float3(1.0 / 2.4)) - 0.055;
        return select(high, low, clamped <= 0.0031308);
    }

    /// The vignette, as a multiplier. `radius` is normalised so the frame corner
    /// is 1.
    inline float vignette(float radius, float strength, float start) {
        float t = saturate((radius - start) / max(1.0 - start, 1e-4));
        return 1.0 - strength * t * t;
    }
}

#endif /* __METAL_VERSION__ */
#endif /* LPShaderCommon_h */
