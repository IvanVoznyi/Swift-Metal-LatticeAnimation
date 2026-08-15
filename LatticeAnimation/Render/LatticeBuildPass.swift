import Foundation
import Metal

/// Builds the maze. Encoded on a reseed or a resize, and on no other frame.
///
/// Five dispatches, no atomics, and the two scans in the middle are what make the
/// result deterministic — see the note at the top of `LPLattice.metal`.
final class LatticeBuildPass: LatticePass {
    private let seedPipeline: MTLComputePipelineState
    private let pairPipeline: MTLComputePipelineState
    private let markPipeline: MTLComputePipelineState
    private let scanPipeline: MTLComputePipelineState
    private let placePipeline: MTLComputePipelineState
    private let walkPipeline: MTLComputePipelineState

    /// The scan is one threadgroup of exactly this many threads. It is not a
    /// dispatch size that can be negotiated: the kernel carries its running total
    /// in a register across the whole array, which only works if one group sees
    /// every element.
    private static let scanThreadsPerGroup = 256

    init?(device: MTLDevice) {
        guard let library = Self.makeLibrary(device: device),
              let seed = Self.computePipeline(library, "kernel_seed_lattice"),
              let pair = Self.computePipeline(library, "kernel_pair_vertices"),
              let mark = Self.computePipeline(library, "kernel_mark_path_starts"),
              let scan = Self.computePipeline(library, "kernel_scan_path_starts"),
              let place = Self.computePipeline(library, "kernel_place_spans"),
              let walk = Self.computePipeline(library, "kernel_walk_paths")
        else { return nil }

        // Refusing to build is the right failure. Discovering at dispatch time
        // that the scan cannot have its 256 threads would mean a maze with every
        // path numbered wrong, which does not look like a bug, it looks like a
        // different picture.
        guard scan.maxTotalThreadsPerThreadgroup >= Self.scanThreadsPerGroup
        else { return nil }

        self.seedPipeline = seed
        self.pairPipeline = pair
        self.markPipeline = mark
        self.scanPipeline = scan
        self.placePipeline = place
        self.walkPipeline = walk
    }

    /// The whole build: cells, junctions, path starts, the two scans, placement
    /// and the walk. Six dispatches, no atomics.
    ///
    /// One trigger rather than the two this used to have. The split existed so a
    /// window drag would re-place the wires without re-hashing the maze, but the
    /// span index is now a function of cell OCCUPANCY rather than of walk order —
    /// which does not depend on the pitch either — so there is nothing left for
    /// the cheap half to skip. The whole thing is about two hundred microseconds.
    ///
    /// Encoded into the same compute encoder as everything else. Dispatches in one
    /// encoder run in submission order and its resources are hazard-tracked, so
    /// every dependency in the chain — and there are five, each reading what the
    /// last wrote — is enforced by the encoder itself. There is no barrier to
    /// place and none would help if there were.
    func encode(_ frame: inout LatticeFrame, field: LatticeField,
                in encoder: MTLComputeCommandEncoder) {
        var uniforms = frame.lattice

        encoder.setBuffer(field.cellStates, at: LPBufferCellStates)
        encoder.setBuffer(field.halfEdgeNext, at: LPBufferHalfEdgeNext)
        encoder.setBuffer(field.halfEdgeKept, at: LPBufferHalfEdgeKept)
        encoder.setBuffer(field.cellOccupied, at: LPBufferCellOccupied)
        encoder.setBuffer(field.pathStartFlags, at: LPBufferPathStartFlags)
        encoder.setBuffer(field.pathStartLengths, at: LPBufferPathStartLengths)
        encoder.setBuffer(field.pathStartScan, at: LPBufferPathStartScan)
        encoder.setBuffer(field.pathSpanScan, at: LPBufferPathSpanScan)
        encoder.setBuffer(field.pathLengths, at: LPBufferPathLengths)
        encoder.setBuffer(field.spanGeometry, at: LPBufferSpanGeometry)
        encoder.setBuffer(field.spanAttributes, at: LPBufferSpanAttributes)
        encoder.setBuffer(field.corners, at: LPBufferCorners)
        encoder.setBuffer(field.counters, at: LPBufferCounters)
        encoder.setUniform(&uniforms)

        // At capacity, not at the live count: a grid that just shrank has to have
        // its tail cleared, and the kernel is the only thing that knows where the
        // tail begins.
        encoder.setComputePipelineState(seedPipeline)
        encoder.dispatchLinear(seedPipeline, threads: LatticeGrid.cellCapacity)

        encoder.setComputePipelineState(pairPipeline)
        encoder.dispatchLinear(pairPipeline, threads: LatticeGrid.vertexCapacity)

        encoder.setComputePipelineState(markPipeline)
        encoder.dispatchLinear(markPipeline, threads: LatticeGrid.halfEdgeCapacity)

        encoder.setComputePipelineState(scanPipeline)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.scanThreadsPerGroup,
                                           height: 1, depth: 1))

        encoder.setComputePipelineState(placePipeline)
        encoder.dispatchLinear(placePipeline, threads: LatticeGrid.cellCapacity)

        encoder.setComputePipelineState(walkPipeline)
        encoder.dispatchLinear(walkPipeline, threads: LatticeGrid.halfEdgeCapacity)
    }
}
