import Foundation
import Metal

/// Sorts the spans and the corner flares into screen tiles. Encoded on a resize
/// and on no other frame.
///
/// Separate from `LatticeBuildPass` because the two have different triggers: the
/// maze depends on the seed, the bins depend on the drawable size. Running them
/// together would re-hash the whole lattice and re-walk every path on every frame
/// of a live window drag, which is sixty rebuilds a second of something that did
/// not change.
final class BinningPass: LatticePass {
    private let spanPipeline: MTLComputePipelineState
    private let cornerPipeline: MTLComputePipelineState

    init?(device: MTLDevice) {
        guard let library = Self.makeLibrary(device: device),
              let spans = Self.computePipeline(library, "kernel_bin_spans"),
              let corners = Self.computePipeline(library, "kernel_bin_corners")
        else { return nil }
        self.spanPipeline = spans
        self.cornerPipeline = corners
    }

    func encode(_ frame: inout LatticeFrame, field: LatticeField,
                in encoder: MTLComputeCommandEncoder) {
        var uniforms = frame.binning

        encoder.setBuffer(field.spanGeometry, at: LPBufferSpanGeometry)
        encoder.setBuffer(field.corners, at: LPBufferCorners)
        encoder.setBuffer(field.counters, at: LPBufferCounters)
        encoder.setBuffer(field.spanBins, at: LPBufferSpanBins)
        encoder.setBuffer(field.spanBinCounts, at: LPBufferSpanBinCounts)
        encoder.setBuffer(field.cornerBins, at: LPBufferCornerBins)
        encoder.setBuffer(field.cornerBinCounts, at: LPBufferCornerBinCounts)
        encoder.setUniform(&uniforms)

        encoder.setComputePipelineState(spanPipeline)
        encoder.dispatchLinear(spanPipeline, threads: frame.geometry.tileCount)

        encoder.setComputePipelineState(cornerPipeline)
        encoder.dispatchLinear(cornerPipeline, threads: frame.geometry.tileCount)
    }
}
