import Foundation
import Metal

/// Where the light is, this frame. The only pass encoded on every frame whose
/// output actually differs from the last one's.
final class IlluminationPass: LatticePass {
    private let pipeline: MTLComputePipelineState

    init?(device: MTLDevice) {
        guard let library = Self.makeLibrary(device: device),
              let pipeline = Self.computePipeline(library, "kernel_illuminate_spans")
        else { return nil }
        self.pipeline = pipeline
    }

    func encode(_ frame: inout LatticeFrame, field: LatticeField,
                palette: MTLTexture, in encoder: MTLComputeCommandEncoder) {
        var uniforms = frame.illumination

        encoder.setBuffer(field.spanAttributes, at: LPBufferSpanAttributes)
        encoder.setBuffer(field.spanGeometry, at: LPBufferSpanGeometry)
        encoder.setBuffer(field.counters, at: LPBufferCounters)
        encoder.setBuffer(field.runnerSegments, at: LPBufferRunnerSegments)
        encoder.setBuffer(field.runnerIndices, at: LPBufferRunnerIndices)
        encoder.setBuffer(field.runnerBinCounts, at: LPBufferRunnerBinCounts)
        encoder.setBuffer(field.runnerBinOffsets, at: LPBufferRunnerBinOffsets)
        encoder.setBuffer(field.illumination, at: LPBufferIllumination)
        encoder.setTexture(palette, at: LPTexturePalette)
        encoder.setUniform(&uniforms)

        // The whole CAPACITY, not the live span count.
        //
        // The CPU does not know the live count and never asks — reading it back
        // would be a GPU-to-CPU synchronisation in the middle of the frame, which
        // is the one thing this design has no room for. At 4096 spans and 32
        // samples this is 131072 threads whatever the maze turned out to be; the
        // tail costs one compare each and returns.
        encoder.setComputePipelineState(pipeline)
        encoder.dispatchLinear(pipeline,
                               threads: LatticeGrid.spanCapacity * frame.geometry.samplesPerSpan)
    }
}
