import Foundation
import Metal

/// Resolves the runner pool and sorts it onto the routes. Two dispatches, every
/// frame, between the static lattice and the light.
///
/// It is its own pass rather than part of `IlluminationPass` because the trigger
/// is the same but the SHAPE is not: this is one thread per runner and one per
/// route — a thousand and sixty-five of them — while illumination is one per
/// sample point, of which there are a hundred and thirty thousand. Fusing them
/// would mean either recomputing the pool in every sample thread or a barrier in
/// the middle of a kernel, and the encoder gives the barrier for free.
final class RunnerPass: LatticePass {
    private let placePipeline: MTLComputePipelineState
    private let countPipeline: MTLComputePipelineState
    private let scanPipeline: MTLComputePipelineState
    private let binPipeline: MTLComputePipelineState

    init?(device: MTLDevice) {
        guard let library = Self.makeLibrary(device: device),
              let place = Self.computePipeline(library, "kernel_walk_runners"),
              let count = Self.computePipeline(library, "kernel_count_runners"),
              let scan = Self.computePipeline(library, "kernel_scan_runner_counts"),
              let bin = Self.computePipeline(library, "kernel_bin_runners")
        else { return nil }
        self.placePipeline = place
        self.countPipeline = count
        self.scanPipeline = scan
        self.binPipeline = bin
    }

    func encode(_ frame: inout LatticeFrame, field: LatticeField,
                in encoder: MTLComputeCommandEncoder) {
        var uniforms = frame.illumination

        encoder.setBuffer(field.cellStates, at: LPBufferCellStates)
        encoder.setBuffer(field.halfEdgeNext, at: LPBufferHalfEdgeNext)
        encoder.setBuffer(field.halfEdgeKept, at: LPBufferHalfEdgeKept)
        encoder.setBuffer(field.pathSpanScan, at: LPBufferPathSpanScan)
        encoder.setBuffer(field.spanAttributes, at: LPBufferSpanAttributes)
        encoder.setBuffer(field.runnerSegments, at: LPBufferRunnerSegments)
        encoder.setBuffer(field.segmentRoutes, at: LPBufferSegmentRoutes)
        encoder.setBuffer(field.segmentCounts, at: LPBufferSegmentCounts)
        encoder.setBuffer(field.counters, at: LPBufferCounters)
        encoder.setBuffer(field.runnerJourneys, at: LPBufferRunnerJourneys)
        encoder.setBuffer(field.runnerIndices, at: LPBufferRunnerIndices)
        encoder.setBuffer(field.runnerBinCounts, at: LPBufferRunnerBinCounts)
        encoder.setBuffer(field.runnerBinOffsets, at: LPBufferRunnerBinOffsets)
        encoder.setUniform(&uniforms)

        // ── The walk, at the LIVE population ─────────────────────────
        // The population is a control, so the CPU knows it — unlike the route
        // count, which the build produces and which is deliberately never read
        // back. Dispatching the capacity instead meant two and a half thousand
        // threads whose only work was to clear six segment slots each, which is
        // six hundred kilobytes of writes a frame for a picture nobody asked for.
        //
        // The slots past the live population keep whatever they last held, and
        // the two scans below read only the live range.
        encoder.setComputePipelineState(placePipeline)
        encoder.dispatchLinear(placePipeline,
                               threads: max(Int(frame.illumination.runnerPopulation), 1))

        encoder.setComputePipelineState(countPipeline)
        encoder.dispatchLinear(countPipeline, threads: LatticeGrid.pathCapacity)

        // One threadgroup, deliberately — see the kernel. `dispatchLinear` would
        // spread it over many and the carry between chunks would be wrong.
        encoder.setComputePipelineState(scanPipeline)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1,
                                                                    depth: 1))

        encoder.setComputePipelineState(binPipeline)
        encoder.dispatchLinear(binPipeline, threads: LatticeGrid.pathCapacity)
    }
}
