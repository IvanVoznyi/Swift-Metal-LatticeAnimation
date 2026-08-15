//
//  LPJourney.metal
//  A runner goes somewhere: it is given a start, an end and a length, it finds a
//  way between them, and what it walks is what is drawn.
//
//  ── The three failures this is shaped by ──────────────────────────────────
//
//  Every earlier version failed the same test — runners that never left the cell
//  they were born in — for a different reason each time, and each looked fixed
//  when it landed.
//
//  1. "Walk a distance, stop when no wire is open." A vertex whose onward wires
//     all happened to be closed ended the journey on the spot. 61 % never
//     finished; the shortest walk on the board was ONE cell.
//
//  2. The same, plus a step of lookahead. Down to 9 %, shortest walk still one
//     cell — once you are standing somewhere, looking further ahead cannot help.
//
//  3. Steering to a destination placed by bearing and distance, then CLAMPED
//     into the lattice. A runner seeded near an edge with an outward bearing had
//     its destination pinned a cell or two away: it arrived at step one and
//     dissolved, having gone nowhere. The clamp silently turned a seventy-cell
//     journey into a one-cell one.
//
//  ── What this does instead ────────────────────────────────────────────────
//
//  * The destination cannot be near the start, by construction rather than by
//    luck. It is drawn uniformly from the cells OUTSIDE a block around the
//    start — counted, then indexed — so a near destination is not improbable,
//    it is not in the set. See `LPJourney::destination`.
//
//  * Finding the way is a depth-first search, best-first ordered, that
//    BACKTRACKS when a branch runs out. The path it has built is its own
//    visited set, so no cell is entered twice and a runner cannot loop.
//
//  * What is drawn is the TRAVERSAL, not the solution. Every move the search
//    makes is a move the runner makes, so walking into a dead end and reversing
//    out of it is something you can watch rather than something that happened
//    invisibly before the first frame was drawn.
//
//  * A closed cell is a wall, not a bad idea. Ranking closed cells last instead
//    of refusing them meant the search never ran out of moves and the
//    backtracking above never once ran on a real board.
//
//  * A runner walled in at birth draws nothing at all, rather than sitting still
//    and fading — a stationary dash that never moves is the failure at the top
//    of this comment, arrived at from the other direction.
//
#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

namespace LPJourney {

    /// Whether a cell was closed at the moment the runner reached it.
    ///
    /// **`whenSeconds`, not now.** A decision taken on the CURRENT gap pattern is
    /// retaken from scratch on every frame, so a cell closing long after a runner
    /// passed rewrites a choice made minutes ago and the whole path downstream of
    /// it moves at once. Measured, that was a per-frame change of 1.59x the mean
    /// against 1.08x. Asking what the gap was doing when the runner was actually
    /// there makes every decision permanent the instant it is made.
    ///
    /// The test is against a LEVEL rather than zero: a cell whose gap is fading
    /// in will be dark by the time the runner is halfway across it.
    inline bool cellIsClosed(device const uint *spanScan, uint cell,
                             constant LPIlluminationUniforms &uniforms,
                             float whenSeconds) {
        float weight = LPKeep::weight(uniforms.seed ^ 0x51ED270Bu,
                                      spanOfCell(spanScan, cell),
                                      whenSeconds,
                                      LP_GRID_GAP_PERIOD_SECONDS * uniforms.gridGapScale,
                                      1.0 - uniforms.gridGapShare,
                                      LP_GRID_GAP_FADE_SECONDS);
        return weight < LP_RUNNER_GAP_AVOID_LEVEL;
    }

    /// How far a cell is from the destination, squared, in cells.
    inline float distanceToTarget(uint cell, uint2 target, uint columns) {
        float2 offset = float2(float(cell % columns), float(cell / columns))
                      - float2(target);
        return dot(offset, offset);
    }

    /// The neighbours of the vertex this half-edge arrives at, ordered so the
    /// most promising comes first.
    ///
    /// Closed cells are not returned at all — see the note below. The order is
    /// nearest the target, then lowest cell index. **The three keys are compared one after another and never
    /// packed into a single number.** Packing them was tried and it is what a
    /// float cannot do: at a squared distance of five million the cell index,
    /// scaled to sit under the distance, falls off the bottom of the significand
    /// and the tie-break silently stops existing — after which Swift and Metal
    /// order equal-distance candidates differently and the two walks diverge.
    /// Comparing in order is exact in both languages, which is what the
    /// agreement check needs.
    inline uint gatherMoves(device const uint *cellStates,
                            device const uint *spanScan,
                            constant LPIlluminationUniforms &uniforms,
                            uint directed, float whenSeconds, uint2 target,
                            thread uint *moves) {
        uint columns = uniforms.latticeColumns;
        uint rows = uniforms.latticeRows;
        uint cell = directed >> 1u;
        uint2 node = LatticeTopology::endpointVertex(cellStates[cell],
                                                     cell % columns, cell / columns,
                                                     directed & 1u);
        float distanceKey[3];
        uint cellKey[3];
        uint count = 0u;
        for (uint slot = 0u; slot < 4u; ++slot) {
            uint cc, cr, wanted, ce;
            if (!LatticeTopology::slotCell(slot, node, columns, rows, cc, cr, wanted, ce)) {
                continue;
            }
            if (LatticeTopology::cellState(cc, cr) != wanted) { continue; }
            uint candidate = cr * columns + cc;
            if (candidate == cell) { continue; }

            // A closed cell is a wall, not a bad idea. Ranking it last instead
            // of refusing it meant the search never ran out of moves, so a dead
            // end was unreachable and the backtracking below never once ran on a
            // real board — measured, zero of 312 trails at the default gaps and
            // zero of 60 with the gaps at maximum. Refusing it is what makes a
            // gap something a runner has to go round.
            if (cellIsClosed(spanScan, candidate, uniforms, whenSeconds)) { continue; }
            float distance = distanceToTarget(candidate, target, columns);
            uint step = candidate * 2u + (1u - ce);

            uint at = count;
            while (at > 0u) {
                uint p = at - 1u;
                bool after = distanceKey[p] != distance ? distanceKey[p] > distance
                           : cellKey[p] > candidate;
                if (!after) { break; }
                distanceKey[at] = distanceKey[p];
                cellKey[at] = cellKey[p];
                moves[at] = moves[p];
                at = p;
            }
            distanceKey[at] = distance;
            cellKey[at] = candidate;
            moves[at] = step;
            count += 1u;
        }
        return count;
    }
}

/// One thread per runner: replay the journey, then write the stretches of dash
/// it currently covers.
///
/// Replayed from the start on every frame with nothing kept between them, which
/// is what keeps a frame a pure function of `(seed, size, time)` — see the note
/// at the top of the file. A journey is at most `LP_RUNNER_WALK_STEPS_MAX` steps
/// of a handful of loads, which measured free: capping the walk at ONE step made
/// no difference to the frame time.
kernel void kernel_walk_runners(device const uint *cellStates [[buffer(LPBufferCellStates)]],
                                device const uint *halfEdgeNext [[buffer(LPBufferHalfEdgeNext)]],
                                device const uint *halfEdgeKept [[buffer(LPBufferHalfEdgeKept)]],
                                device const uint *spanScan [[buffer(LPBufferPathSpanScan)]],
                                device const LPSpanAttributes *spanAttributes [[buffer(LPBufferSpanAttributes)]],
                                device const uint *counters [[buffer(LPBufferCounters)]],
                                device LPRunnerSegment *segments [[buffer(LPBufferRunnerSegments)]],
                                device uint *segmentRoutes [[buffer(LPBufferSegmentRoutes)]],
                                device uint *segmentCounts [[buffer(LPBufferSegmentCounts)]],
                                device LPRunnerJourney *journeys [[buffer(LPBufferRunnerJourneys)]],
                                constant LPIlluminationUniforms &uniforms [[buffer(LPBufferSettings)]],
                                uint runnerIndex [[thread_position_in_grid]]) {
    if (runnerIndex >= uint(LP_RUNNER_POPULATION_MAXIMUM)) { return; }
    uint slotBase = runnerIndex * uint(LP_RUNNER_TRAIL_SEGMENTS);

    // Empty every slot first. A runner writing fewer segments than last frame
    // would otherwise leave a stale one lit on a route it is nowhere near.
    for (uint slot = 0u; slot < uint(LP_RUNNER_TRAIL_SEGMENTS); ++slot) {
        segments[slotBase + slot].pathIndex = LP_RUNNER_NO_PATH;
        segmentRoutes[slotBase + slot] = LP_RUNNER_NO_PATH;
    }
    segmentCounts[runnerIndex] = 0u;

    uint spanCount = counters[LPCounterSpanCount];
    if (runnerIndex >= uniforms.runnerPopulation || spanCount == 0u
        || uniforms.latticeColumns == 0u) {
        return;
    }

    uint size = LPRunner::sizeClass(runnerIndex,
                                    uint3(uniforms.cumulativeCountTiny,
                                          uniforms.cumulativeCountShort,
                                          uniforms.cumulativeCountMedium));
    uint identity = LPHash::combine(uniforms.seed ^ 0xC2B2AE35u, runnerIndex);
    float spanPixels = uniforms.spanLengthPixels;
    int generation = LPRunner::currentGeneration(identity, size, uniforms.timeSeconds,
                                                 spanPixels);
    uint root = LPRunner::journeyRoot(uniforms.seed, runnerIndex, generation);

    // Static for the journey, and already in pixels — the polyline's length.
    float dashLength = LPRunner::dashLengthPixels(root, size);

    float speedSpans = LPRunner::speedSpansPerSecond(identity);
    float speed = speedSpans * spanPixels * max(uniforms.runnerSpeedScale, 0.01);
    float journeyStart = LPRunner::journeyStartSeconds(identity, size, generation,
                                                       spanPixels);
    float age = uniforms.timeSeconds - journeyStart;
    float covered = LPRunner::travelled(speed, age);
    float stepSeconds = spanPixels / max(speed, 1e-3);

    // ── Walking the way, dead ends included ──────────────────────────────
    // A depth-first search from the start cell to the destination, taking the
    // most promising neighbour first and BACKTRACKING when a branch runs out.
    // The stack it builds is its own visited set, which is what stops the runner
    // ever revisiting a cell and so what stops it looping.
    //
    // **What is drawn is the TRAVERSAL, not the solution.** The search used to
    // run to completion and the runner walked the simple path that came out of
    // it, so a dead end was explored invisibly and the light never reversed. Now
    // every move the search makes is a move the runner makes: down a branch,
    // and back out of it again when it fails. Reaching a dead end and returning
    // to the previous cell is a thing you can watch, which is the point.
    //
    // **The gap state is read at the time the runner would BE at that depth**,
    // never at the current time. A search keyed on the present is redone from
    // scratch every frame, so a cell closing long after the runner passed
    // rewrites a decision already drawn and the whole path jumps. Keyed on
    // arrival time, every decision is permanent the moment it is made, and the
    // search still reroutes around anything that will be shut when it gets
    // there — which is what "reroute" has to mean for a picture that is a pure
    // function of the clock.
    uint pathStep[LP_RUNNER_WALK_STEPS_MAX];
    uchar tried[LP_RUNNER_WALK_STEPS_MAX];

    // The last few cells the runner actually moved through, in move order, which
    // is what the polyline is drawn along. A ring rather than the stack, because
    // the stack unwinds on a backtrack and the drawn trail must not: the runner
    // was there, and its tail is still there.
    constexpr uint kTrailSize = uint(LP_RUNNER_TRAIL_SEGMENTS) + 2u;
    uint trailStep[kTrailSize];
    for (uint i = 0u; i < kTrailSize; ++i) { trailStep[i] = LP_RUNNER_NO_PATH; }

    LPJourney::Window window = LPJourney::visibleWindow(uniforms);
    uint startCell = LPJourney::startCell(root, window, uniforms.latticeColumns);
    if (startCell >= spanCount) { return; }
    uint2 target = LPJourney::destination(root,
                                          uint2(startCell % uniforms.latticeColumns,
                                                startCell / uniforms.latticeColumns),
                                          window);
    uint targetCell = target.y * uniforms.latticeColumns + target.x;

    pathStep[0] = startCell * 2u + (LPHash::combine(root, 8u) & 1u);
    tried[0] = 0;
    trailStep[0] = pathStep[0];

    uint depth = 0u;
    uint stepsWalked = 1u;
    uint arrivedAt = 0u;
    uint state = startCell == targetCell ? uint(LPRunnerArrived) : uint(LPRunnerRunning);

    // Only as far as the runner has actually got. Replaying the whole search
    // every frame would be work whose result is thrown away — the head is at
    // `covered`, and nothing past it is drawn.
    uint reach = min(uint(max(covered, 0.0) / max(spanPixels, 1.0)) + 2u,
                     uint(LP_RUNNER_SEARCH_BUDGET));

    // The moves belong to the node, not to the attempt: gathering them costs
    // three gap hashes, and gathering them again for every child tripled the
    // frame. They are re-gathered only when the search actually moves to a
    // different depth, which in the common case — a descent with no backtracking
    // — is exactly once per node.
    uint moves[3];
    uint count = 0u;
    int gatheredAt = -1;

    while (state == uint(LPRunnerRunning) && stepsWalked < reach) {
        uint directed = pathStep[depth];
        float whenSeconds = journeyStart + float(stepsWalked) * stepSeconds;

        if (gatheredAt != int(depth)) {
            count = LPJourney::gatherMoves(cellStates, spanScan, uniforms,
                                           directed, whenSeconds, target, moves);
            gatheredAt = int(depth);
        }

        uint choice = uint(tried[depth]);
        tried[depth] = uchar(min(choice + 1u, 255u));

        // Nothing left down here. Step BACK to the previous cell — a real move,
        // drawn like any other — and carry on from there.
        if (choice >= count || depth + 1u >= uint(LP_RUNNER_WALK_STEPS_MAX)) {
            if (depth == 0u) {
                // Walled in with nowhere left to try. The runner dissolves where
                // it stands rather than pretending to reach an end it cannot.
                state = uint(LPRunnerEnclosed);
                break;
            }
            depth -= 1u;
            gatheredAt = -1;
            trailStep[stepsWalked % kTrailSize] = pathStep[depth];
            stepsWalked += 1u;
            continue;
        }

        uint step = moves[choice];
        uint nextCell = step >> 1u;

        // Already on the stack: taking it would close a loop. Rejected without
        // moving, so it costs the search a turn but costs the runner nothing.
        bool visited = false;
        for (uint i = 0u; i <= depth; ++i) {
            if ((pathStep[i] >> 1u) == nextCell) { visited = true; break; }
        }
        if (visited) { continue; }

        depth += 1u;
        gatheredAt = -1;
        pathStep[depth] = step;
        tried[depth] = 0;
        trailStep[stepsWalked % kTrailSize] = step;
        stepsWalked += 1u;

        if (nextCell == targetCell) {
            state = uint(LPRunnerArrived);
            arrivedAt = stepsWalked - 1u;
        }
    }

    // Running out of the replay window is not an outcome — it just means the
    // head has not got that far yet.
    uint steps = stepsWalked;

    // What the journey IS, written out once per frame. Nothing in the render
    // path reads this back; it exists so the three static properties can be
    // asserted directly rather than inferred from the picture.
    LPRunnerJourney journey;
    journey.startCell = startCell;
    journey.endCell = targetCell;
    journey.lengthPixels = dashLength;
    journey.pathSteps = steps;
    journey.state = state;

    // **Born walled in: draw nothing at all.** With closed cells impassable a
    // runner can spawn on one whose every neighbour is shut, and it then has
    // nowhere to go on step one. Lighting it would put a stationary dash on the
    // board that never moves and then fades — which is precisely the "it never
    // leaves the cell it spawned in" failure this whole line of work exists to
    // remove. It costs a runner from the population for one generation, which is
    // invisible, against a stuck light, which is not.
    if (state == uint(LPRunnerEnclosed) && steps <= 1u) {
        journey.headDistancePixels = 0.0;
        journeys[runnerIndex] = journey;
        return;
    }

    // ── Where the head and tail are ──────────────────────────────────────
    // The head runs on while the dash retracts rather than parking at the end
    // point: a stopped head is the brightest part of a runner standing still,
    // and if it stops on a junction it reads as a light switching on there.
    float walkedPixels = float(steps - 1u) * spanPixels;
    // Where the runner stops: at the end point if it got there, at the last cell
    // it could reach if it is walled in, and nowhere yet if it is still going.
    float arrival = state == uint(LPRunnerArrived) ? float(arrivedAt) * spanPixels
                  : state == uint(LPRunnerEnclosed) ? walkedPixels
                                                    : INFINITY;
    float head = min(covered, min(walkedPixels, arrival));

    float visible;
    if (covered < arrival) {
        visible = min(covered, dashLength);
    } else {
        float sinceArrival = (covered - arrival) / max(speed, 1e-3);
        float shrink = max(LPRunner::shrinkSeconds(identity, size, spanPixels), 1e-3);
        visible = dashLength
                * (1.0 - LPRunner::smootherstep01(sinceArrival / shrink));
    }
    float tail = head - max(visible, 0.0);
    journey.headDistancePixels = head;
    journeys[runnerIndex] = journey;
    if (head <= tail) { return; }

    // The last stretch of a dissolve is a FADE, not a shrink: a retracting dash
    // passes through lengths shorter than the gap between illumination samples,
    // and a sub-sample dash flickers. Six sample intervals, measured — the spike
    // count over 48 frames went 316 at 1.5 intervals, 71 at 3.0, 12 at 4.5, 1 at 6.
    float resolvable = 6.0 * uniforms.spanLengthPixels
                     / float(max(uniforms.samplesPerSpan - 1u, 1u));
    float dissolveFade = saturate(visible / max(resolvable, 1e-3));

    float radiance = max(LPHash::spreadFloat(LPHash::combine(root, 2u),
                                             LP_RUNNER_RADIANCE_MEAN,
                                             LP_RUNNER_RADIANCE_SPREAD), 0.0)
                   * uniforms.runnerRadianceScale;
    float hueOffset = LPHash::spreadFloat(LPHash::combine(root, 3u), 0.0,
                                          LP_RUNNER_HUE_JITTER);

    // ── The dash, cut into stretches by route ────────────────────────────
    // Walked newest-first so that a dash needing more stretches than there are
    // slots loses the far end of its TAIL, which is the faintest part of it.
    uint firstStep = uint(max(tail, 0.0) / max(spanPixels, 1.0));
    uint lastStep = min(uint(head / max(spanPixels, 1.0)), steps - 1u);
    // The ring only holds the last `kTrailSize` moves. A dash longer than that
    // would ask for cells that have been overwritten — clamp instead of reading
    // a stale one, which is the truncation `LP_RUNNER_TRAIL_SEGMENTS` is sized
    // to prevent in the first place.
    if (lastStep + 1u > kTrailSize && firstStep + kTrailSize <= lastStep + 1u) {
        firstStep = lastStep + 1u - kTrailSize;
    }

    uint written = 0u;
    uint step = lastStep + 1u;
    while (step > firstStep && written < uint(LP_RUNNER_TRAIL_SEGMENTS)) {
        step -= 1u;
        if (step >= steps) { continue; }
        uint move = trailStep[step % kTrailSize];
        if (move == LP_RUNNER_NO_PATH) { continue; }
        uint cell = move >> 1u;

        uint spanIndex = LPJourney::spanOfCell(spanScan, cell);
        if (spanIndex >= spanCount) { continue; }
        LPSpanAttributes attributes = spanAttributes[spanIndex];
        if (attributes.pathLengthPixels <= 0.0) { continue; }

        // Which end the ROUTE entered this cell by, against which end the RUNNER
        // came in at: when they agree the runner's distance runs with the route's
        // arc, and when they disagree it runs against it.
        uint routeEntry = (attributes.stepIndex >> LP_STEP_ENTRY_ENDPOINT_SHIFT) & 1u;
        bool withArc = (1u - (move & 1u)) == routeEntry;
        float cellDistanceLow = float(step) * spanPixels;

        LPRunnerSegment segment;
        segment.pathIndex = attributes.pathIndex;
        segment.arcLowPixels = attributes.arcStartPixels;
        segment.arcHighPixels = attributes.arcStartPixels + spanPixels;
        segment.distanceAtArcLow = withArc ? cellDistanceLow
                                           : cellDistanceLow + spanPixels;
        segment.arcDirection = withArc ? 1.0 : -1.0;
        segment.headDistance = head;
        // The CURRENT extent, not the length it grows to — the shrink otherwise
        // only removes whole cells and a dash inside one cell never shrinks.
        segment.dashLengthPixels = max(visible, 1e-3);
        segment.radiance = radiance * dissolveFade;
        segment.hueOffsetDegrees = hueOffset;
        segment.pitchScale = attributes.pitchScale;
        segments[slotBase + written] = segment;
        segmentRoutes[slotBase + written] = attributes.pathIndex;
        written += 1u;
    }

    segmentCounts[runnerIndex] = written;
}
