//
//  LPRunners.metal
//  The population, resolved once per frame.
//
//  Four dispatches sit between the static lattice and the illumination pass, and
//  they exist so that the number of runners on the board can be a number a person
//  states rather than one that falls out of the geometry.
//
//  **Why the pool needs any passes at all.** The previous model gave every route
//  a fixed set of slots and hashed each one from `(route, slot, generation)`. A
//  span consulted only its own route's slots, so nothing had to be searched and
//  nothing had to be stored — but the population was `routes x slots`, which is
//  sixty-five times whatever, and "five hundred runners" is not expressible in
//  it. Inverting to a pool makes the count exact and moves the question to: which
//  runners are on THIS route?
//
//  **The obvious answers are both bad.** Asking every sample point to scan the
//  whole pool is a hundred and thirty thousand threads times a thousand runners.
//  Building per-route lists with an atomic append is cheap but hands out slots in
//  thread-completion order, which differs run to run — and since the illumination
//  pass SUMS the runners it finds, and float addition is not associative, that
//  would make the same seed and time stop reproducing byte for byte. Determinism
//  here is not a nicety; it is the one property every measurement rests on.
//
//  **So the loop is inverted instead.** One thread per ROUTE walks the pool in
//  index order and takes its own members. No atomic, output in runner-index order
//  and so identical every run. The work is `routes x population`, which at
//  sixty-five and a thousand is sixty-five thousand iterations of a single
//  compare against a value already in cache — less than a microsecond, and it
//  replaces a per-sample loop that was fifty-two long.
//
//  **It is a counting sort, in three parts, and the middle one is why.** Fixed
//  per-route bins were tried first and overflowed on the first run: routes are
//  one to a hundred and sixty-five spans long, runners are drawn uniformly over
//  spans so that the board fills evenly, and the longest route therefore holds a
//  fifth of the whole pool while most hold none. Counting first, prefix-summing
//  the counts into offsets, and only then writing costs one extra pass over a
//  number that is already tiny, and in exchange there is no capacity anywhere to
//  be wrong about.
//

#include <metal_stdlib>
#include "LPBridge.h"
#include "LPShaderCommon.h"

using namespace metal;

/// Part one of the sort: how many stretches of dash each route holds.
///
/// **Over SEGMENTS, not over runners** — and over a packed array of their
/// ROUTES rather than over the records themselves. Testing one field of a
/// 40-byte record fetched a cache line per four-byte answer, and this scan runs
/// `routes x population x LP_RUNNER_TRAIL_SEGMENTS` times; splitting the field
/// out was worth a third of the whole frame. A runner that can detour no longer
/// belongs to one route — its dash may straddle the one it was on and whatever
/// it stepped across to — so what a route needs is the stretches lying on it.
/// The scan is `routes x population x LP_RUNNER_TRAIL_SEGMENTS`, which at
/// sixty-five routes and three thousand runners is a million compares against
/// values already in cache.
kernel void kernel_count_runners(device const uint *segmentRoutes [[buffer(LPBufferSegmentRoutes)]],
                                 device const uint *segmentCounts [[buffer(LPBufferSegmentCounts)]],
                                 device const uint *counters [[buffer(LPBufferCounters)]],
                                 device uint *runnerBinCounts [[buffer(LPBufferRunnerBinCounts)]],
                                 constant LPIlluminationUniforms &uniforms [[buffer(LPBufferSettings)]],
                                 uint pathIndex [[thread_position_in_grid]]) {
    if (pathIndex >= uint(LP_PATH_CAPACITY)) { return; }
    // Cleared rather than skipped past the live route count, because the scan
    // below sums the WHOLE array and a stale count from a larger build would
    // shift every offset after it.
    if (pathIndex >= counters[LPCounterPathCount]) {
        runnerBinCounts[pathIndex] = 0u;
        return;
    }

    // Only the slots a runner actually filled — see `LPBufferSegmentCounts`. A
    // dash is one to three cells most of the time out of twelve slots, so a flat
    // loop over the capacity spends nine tenths of itself on empties.
    uint population = min(uniforms.runnerPopulation,
                          uint(LP_RUNNER_POPULATION_MAXIMUM));
    uint count = 0u;
    for (uint runner = 0u; runner < population; ++runner) {
        uint base = runner * uint(LP_RUNNER_TRAIL_SEGMENTS);
        uint written = segmentCounts[runner];
        for (uint slot = 0u; slot < written; ++slot) {
            if (segmentRoutes[base + slot] == pathIndex) { count += 1u; }
        }
    }
    runnerBinCounts[pathIndex] = count;

}

constant uint kRunnerScanThreadsPerGroup = 256u;
constant uint kRunnerScanMaxSimdGroups = 32u;

/// Part two: the counts become offsets.
///
/// One threadgroup over the whole route array, the same shape as
/// `kernel_scan_path_starts` and for the same reason — there are at most a few
/// thousand entries, `simd_prefix_inclusive_sum` does a simdgroup's worth in one
/// instruction, and a second dispatch to stitch groups together would cost more
/// than the small serial loop it saved.
kernel void kernel_scan_runner_counts(device const uint *runnerBinCounts [[buffer(LPBufferRunnerBinCounts)]],
                                      device uint *runnerBinOffsets [[buffer(LPBufferRunnerBinOffsets)]],
                                      uint threadIndex [[thread_position_in_threadgroup]],
                                      uint laneIndex [[thread_index_in_simdgroup]],
                                      uint laneCount [[threads_per_simdgroup]],
                                      uint simdIndex [[simdgroup_index_in_threadgroup]],
                                      uint simdCount [[simdgroups_per_threadgroup]]) {
    threadgroup uint simdTotals[kRunnerScanMaxSimdGroups];

    uint count = uint(LP_PATH_CAPACITY);
    uint carry = 0u;

    for (uint base = 0u; base < count; base += kRunnerScanThreadsPerGroup) {
        uint index = base + threadIndex;
        uint value = index < count ? runnerBinCounts[index] : 0u;

        uint inclusive = simd_prefix_inclusive_sum(value);
        if (laneIndex == laneCount - 1u) { simdTotals[simdIndex] = inclusive; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint precedingSimds = 0u;
        for (uint s = 0u; s < simdIndex; ++s) { precedingSimds += simdTotals[s]; }
        uint chunkTotal = 0u;
        for (uint s = 0u; s < simdCount; ++s) { chunkTotal += simdTotals[s]; }

        if (index < count) {
            runnerBinOffsets[index] = carry + precedingSimds + inclusive - value;
        }

        // Every thread has finished reading `simdTotals` before the next lap
        // overwrites it. The barrier is uniform because the loop bound is.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        carry += chunkTotal;
    }
}

/// Part three: each route writes its own members at its own offset.
///
/// The same inverted loop as the count, so it visits the runners in the same
/// order and the group comes out ascending. Nothing is shared between threads —
/// the offsets already partition the array — so there is no atomic and no
/// possibility of two routes writing the same word.
kernel void kernel_bin_runners(device const uint *segmentRoutes [[buffer(LPBufferSegmentRoutes)]],
                               device const uint *segmentCounts [[buffer(LPBufferSegmentCounts)]],
                               device const uint *counters [[buffer(LPBufferCounters)]],
                               device const uint *runnerBinOffsets [[buffer(LPBufferRunnerBinOffsets)]],
                               device uint *runnerIndices [[buffer(LPBufferRunnerIndices)]],
                               constant LPIlluminationUniforms &uniforms [[buffer(LPBufferSettings)]],
                               uint pathIndex [[thread_position_in_grid]]) {
    if (pathIndex >= counters[LPCounterPathCount]) { return; }

    uint population = min(uniforms.runnerPopulation,
                          uint(LP_RUNNER_POPULATION_MAXIMUM));
    uint cursor = runnerBinOffsets[pathIndex];

    // The same nested walk as the count, in the same order, so the group comes
    // out ascending in slot index and the sum stays deterministic.
    for (uint runner = 0u; runner < population; ++runner) {
        uint base = runner * uint(LP_RUNNER_TRAIL_SEGMENTS);
        uint written = segmentCounts[runner];
        for (uint slot = 0u; slot < written; ++slot) {
            if (segmentRoutes[base + slot] != pathIndex) { continue; }
            runnerIndices[cursor] = base + slot;
            cursor += 1u;
        }
    }
}
