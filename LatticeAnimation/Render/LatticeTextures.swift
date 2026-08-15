import Foundation
import Metal

/// The scene and the bloom chain, remade only when the drawable changes size.
///
/// `rgba16Float` throughout. The scene is a sum of overlapping wire profiles and
/// the darkest thing in it — the ghost maze — sits around three hundredths of the
/// range, so an eight-bit intermediate would quantise the whole picture's floor
/// to about eight distinct values and the gradient would band before the bloom
/// ever saw it.
final class LatticeTextures {
    private let device: MTLDevice
    private(set) var scene: MTLTexture?
    private(set) var bloom: [MTLTexture] = []
    /// Two progressively smaller copies of the SCENE — not of the bright-pass —
    /// for the defocused bands at the top and bottom.
    ///
    /// **A downsampled texture read bilinearly IS the blur.** The first attempt
    /// sampled the full-resolution scene on a twelve-tap disc, and on wires a
    /// pixel and a half wide that produced twelve visible COPIES of each wire
    /// rather than a blur — sparse taps on high-frequency detail give replicas,
    /// and no amount of jittering the ring angles hides it. Halving the
    /// resolution with the thirteen-tap filter the bloom already uses removes the
    /// frequencies that alias, and then one bilinear read is smooth by
    /// construction.
    ///
    /// Quarter and sixteenth of the frame's pixels, so the pair costs about a
    /// third of one full-size texture.
    private(set) var defocus: [MTLTexture] = []

    private var width = 0
    private var height = 0

    init(device: MTLDevice) {
        self.device = device
    }

    /// Returns false when the drawable is one the bin buffers are not sized for,
    /// in which case the caller skips the frame. Refusing is the graceful failure;
    /// the alternative is writing past the end of `spanBins`.
    func resizeIfNeeded(width newWidth: Int, height newHeight: Int) -> Bool {
        let tiles = ((newWidth + TileGrid.tileWidth - 1) / TileGrid.tileWidth)
            * ((newHeight + TileGrid.tileWidth - 1) / TileGrid.tileWidth)
        guard newWidth > 0, newHeight > 0, tiles <= TileGrid.maximumTileCount else {
            return false
        }
        guard newWidth != width || newHeight != height || scene == nil else { return true }

        guard let scene = makeTexture(width: newWidth, height: newHeight,
                                      label: "scene") else { return false }

        var levels: [MTLTexture] = []
        levels.reserveCapacity(CompositeChain.bloomLevels)
        var levelWidth = newWidth
        var levelHeight = newHeight
        for level in 0..<CompositeChain.bloomLevels {
            levelWidth = max(levelWidth / 2, 1)
            levelHeight = max(levelHeight / 2, 1)
            guard let texture = makeTexture(width: levelWidth, height: levelHeight,
                                            label: "bloom \(level)") else { return false }
            levels.append(texture)
        }

        var defocusLevels: [MTLTexture] = []
        var defocusWidth = newWidth
        var defocusHeight = newHeight
        for level in 0..<2 {
            defocusWidth = max(defocusWidth / 2, 1)
            defocusHeight = max(defocusHeight / 2, 1)
            guard let texture = makeTexture(width: defocusWidth, height: defocusHeight,
                                            label: "defocus \(level)") else { return false }
            defocusLevels.append(texture)
        }

        self.scene = scene
        self.bloom = levels
        self.defocus = defocusLevels
        self.width = newWidth
        self.height = newHeight
        return true
    }

    private func makeTexture(width: Int, height: Int, label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
        // Private: nothing on the CPU ever reads one of these. A headless render
        // reads the DRAWABLE, which is a different texture and a different
        // question.
        descriptor.storageMode = .private
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }
}
