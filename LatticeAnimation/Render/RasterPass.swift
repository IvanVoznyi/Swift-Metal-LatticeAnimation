import Foundation
import Metal

/// Turns the wires into pixels. The expensive one.
final class RasterPass: LatticePass {
    private let pipeline: MTLComputePipelineState

    private static let threadgroupWidth = TileGrid.tileWidth
    private static let threadgroupHeight = TileGrid.threadgroupHeight
    private static var threadgroupThreads: Int { threadgroupWidth * threadgroupHeight }

    init?(device: MTLDevice) {
        guard let library = Self.makeLibrary(device: device),
              let pipeline = Self.computePipeline(library, "kernel_render_tiles")
        else { return nil }

        // The threadgroup is 32 wide because a tile is 32 wide — a group has to
        // cover a whole tile column so that it reads exactly one bin list. If a
        // device could not run 32 x 8 threads in a group the cooperative load
        // would have to change shape, so it is worth refusing to build rather
        // than discovering it as a dispatch failure.
        guard pipeline.maxTotalThreadsPerThreadgroup >= Self.threadgroupThreads
        else { return nil }

        self.pipeline = pipeline
    }

    func encode(_ frame: inout LatticeFrame, field: LatticeField,
                destination: MTLTexture, in encoder: MTLComputeCommandEncoder) {
        var uniforms = frame.raster

        encoder.setBuffer(field.spanBins, at: LPBufferSpanBins)
        encoder.setBuffer(field.spanBinCounts, at: LPBufferSpanBinCounts)
        encoder.setBuffer(field.cornerBins, at: LPBufferCornerBins)
        encoder.setBuffer(field.cornerBinCounts, at: LPBufferCornerBinCounts)
        encoder.setBuffer(field.spanGeometry, at: LPBufferSpanGeometry)
        encoder.setBuffer(field.corners, at: LPBufferCorners)
        encoder.setBuffer(field.illumination, at: LPBufferIllumination)
        encoder.setTexture(destination, at: LPTextureDestination)
        encoder.setUniform(&uniforms)
        encoder.setComputePipelineState(pipeline)

        // `dispatchThreadgroups`, not `dispatchThreads`, and the difference
        // matters here. Non-uniform threadgroups would let Metal shrink the group
        // at the right-hand edge of the grid — and a shrunken group covers less
        // than a whole tile column, so its cooperative load would read a bin list
        // it only partly needs while another group read the same one again. The
        // kernel handles the overhang itself, past both barriers.
        let groupsWide = (Int(uniforms.viewportWidthPixels) + Self.threadgroupWidth - 1)
            / Self.threadgroupWidth
        let groupsHigh = (Int(uniforms.viewportHeightPixels) + Self.threadgroupHeight - 1)
            / Self.threadgroupHeight
        guard groupsWide > 0, groupsHigh > 0 else { return }

        encoder.dispatchThreadgroups(
            MTLSize(width: groupsWide, height: groupsHigh, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadgroupWidth,
                                           height: Self.threadgroupHeight, depth: 1))
    }
}
