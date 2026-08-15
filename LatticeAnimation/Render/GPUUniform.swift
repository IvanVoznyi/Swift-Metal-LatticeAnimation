import Foundation
import Metal

/// The Swift half of the bridge.
///
/// `LPBridge.h` is the LAYOUT contract — it makes it impossible for the two
/// languages to disagree about what a struct looks like. These protocols are the
/// ENCODING contract, and they answer a different question: which slot does this
/// uniform go in, and who is allowed to put it there.
///
/// Without them every encoder repeats
///
///     encoder.setBytes(&uniforms, length: MemoryLayout<LPRasterUniforms>.stride,
///                      index: Int(LPBufferSettings.rawValue))
///
/// at thirty call sites, and each one is an opportunity to pass the wrong stride
/// or the wrong index — two mistakes that produce garbage rather than a compile
/// error. Stating the slot once, on the type, removes both.

/// A POD struct from `LPBridge.h` that a shader reads from a known buffer slot.
protocol GPUUniform {
    static var bufferIndex: LPBufferIndex { get }
}

extension LPLatticeUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}
extension LPBinningUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}
extension LPIlluminationUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}
extension LPRasterUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}
extension LPBloomUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}
extension LPCompositeUniforms: GPUUniform {
    static var bufferIndex: LPBufferIndex { LPBufferSettings }
}

extension MTLComputeCommandEncoder {
    /// `withUnsafeBytes` rather than passing `&uniform` straight to `setBytes`.
    ///
    /// Handing an `inout` of a generic parameter to a raw-pointer API makes the
    /// compiler warn, and the warning is a fair one in general: a generic `T`
    /// might contain a class reference, and copying its bits into a GPU buffer
    /// would be copying a pointer the GPU cannot follow. It does not apply here —
    /// every `GPUUniform` is a POD struct imported from `LPBridge.h` — but taking
    /// the bytes explicitly says so at the call site instead of silencing it.
    ///
    /// It also uses the buffer's real `count` rather than `stride`, which is the
    /// stricter of the two and the one Metal actually wants.
    ///
    /// Metal copies the bytes into the command buffer before this returns, so the
    /// caller's copy may die immediately afterwards; that is what makes it safe
    /// to pass a local.
    func setUniform<Uniform: GPUUniform>(_ uniform: inout Uniform) {
        withUnsafeBytes(of: uniform) { raw in
            setBytes(raw.baseAddress!, length: raw.count,
                     index: Int(Uniform.bufferIndex.rawValue))
        }
    }

    func setBuffer(_ buffer: MTLBuffer, at slot: LPBufferIndex) {
        setBuffer(buffer, offset: 0, index: Int(slot.rawValue))
    }

    func setTexture(_ texture: MTLTexture, at slot: LPTextureIndex) {
        setTexture(texture, index: Int(slot.rawValue))
    }
}

extension MTLRenderCommandEncoder {
    func setFragmentUniform<Uniform: GPUUniform>(_ uniform: inout Uniform) {
        withUnsafeBytes(of: uniform) { raw in
            setFragmentBytes(raw.baseAddress!, length: raw.count,
                             index: Int(Uniform.bufferIndex.rawValue))
        }
    }

    func setFragmentTexture(_ texture: MTLTexture, at slot: LPTextureIndex) {
        setFragmentTexture(texture, index: Int(slot.rawValue))
    }
}

/// What every pass in `Render/` is: something built once against a device, that
/// encodes work for a frame and owns no per-frame storage.
///
/// The renderer holds these as concrete types rather than as an array of
/// existentials, because the order they run in is not data — it is the pipeline,
/// and writing it out in `Renderer.draw` is the clearest possible statement of
/// what a frame is.
protocol LatticePass {
    init?(device: MTLDevice)
}

extension LatticePass {
    /// Both call sites want the same fallback: the default library normally, and
    /// the framework bundle's when the app is being hosted rather than run.
    static func makeLibrary(device: MTLDevice) -> MTLLibrary? {
        device.makeDefaultLibrary()
            ?? (try? device.makeDefaultLibrary(bundle: Bundle(for: BundleToken.self)))
    }

    static func computePipeline(_ library: MTLLibrary,
                                _ name: String) -> MTLComputePipelineState? {
        guard let function = library.makeFunction(name: name) else { return nil }
        return try? library.device.makeComputePipelineState(function: function)
    }
}

/// `Bundle(for:)` needs a class, and a protocol extension has none to hand.
private final class BundleToken {}

// ─── Dispatch ─────────────────────────────────────────────────────────────

extension MTLComputeCommandEncoder {
    /// The one-dimensional dispatch every pass in this project uses for its
    /// per-element kernels.
    ///
    /// `dispatchThreads` rather than `dispatchThreadgroups`, so Metal handles the
    /// ragged end of the grid and no kernel has to carry a bounds check it would
    /// only get wrong once. The tile kernel is the sole exception, and the
    /// comment where it dispatches says why.
    func dispatchLinear(_ pipeline: MTLComputePipelineState, threads: Int) {
        guard threads > 0 else { return }
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// The two-dimensional one, for the texture passes.
    func dispatchPlanar(_ pipeline: MTLComputePipelineState, width: Int, height: Int) {
        guard width > 0, height > 0 else { return }
        let groupWidth = min(pipeline.threadExecutionWidth, width)
        let groupHeight = min(max(pipeline.maxTotalThreadsPerThreadgroup
                                  / max(groupWidth, 1), 1), height)
        dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: groupWidth,
                                                       height: groupHeight, depth: 1))
    }
}
