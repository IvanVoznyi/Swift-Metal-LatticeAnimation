import Foundation
import Metal

/// The hue ramp, baked once into a 256-texel strip.
///
/// A lookup rather than an HSV conversion in the shader, because the reference's
/// colours are not what HSV produces. Pure HSV at full saturation gives a green
/// that is far brighter than its blue and a cyan that is nearly white, and the
/// picture that comes out reads as a test pattern. The anchors below were picked
/// off the reference and the ramp between them is the palette.
///
/// Baking is 256 texels of interpolation — microseconds — so it happens inline on
/// the render thread when the palette would change, rather than being pushed onto
/// a queue whose synchronisation would cost more than the work.
enum PaletteLUT {
    /// Hue in degrees, and the colour that hue should be, as sRGB hex.
    ///
    /// The endpoints are the same colour at 0 and 360, which is what makes the
    /// texture's `address::repeat` wrap seamlessly — a pulse whose hue sweeps past
    /// 360 has to come round to red without a seam, and it sweeps past 360 all the
    /// time: the measured sequence starts at 310 and runs 225 degrees.
    private static let anchors: [(hue: Float, hex: UInt32)] = [
        (0,   0xFF2D1A),   // red
        (30,  0xFF7A18),   // orange
        (55,  0xFFD23A),   // yellow
        (100, 0x66E04A),   // green
        (160, 0x29E0B0),   // teal
        (200, 0x2BC8F0),   // cyan
        (250, 0x5A6BF0),   // blue
        (300, 0xE048E0),   // magenta
        (330, 0xFF3E8A),   // pink
        (360, 0xFF2D1A),   // red again
    ]

    /// How far the ramp is pushed towards equal luminance.
    ///
    /// Zero leaves the anchors alone, and their blue is a quarter the luminance of
    /// their yellow — so a blue pulse and a yellow pulse of the SAME radiance look
    /// like different effects rather than the same effect in two colours. One
    /// flattens them completely, which is worse the other way: it lifts the blues
    /// until they are pastel. A square root splits the difference, and it is the
    /// only number here that was chosen by looking rather than by measuring.
    private static let luminanceFlattening: Float = 0.5
    private static let targetLuminance: Float = 0.42

    static func makeTexture(device: MTLDevice) -> MTLTexture? {
        let size = PaletteMapping.size

        // ── Sixteen-bit unorm, not half float ────────────────────────────
        // The ramp is NORMALISED so its brightest texel is exactly 1, and the
        // absolute scale it loses is arbitrary — every use of this texture
        // multiplies it by a radiance. What that buys is a format every Metal
        // device can filter: linear filtering of a 32-bit float texture needs
        // `supports32BitFloatFiltering`, and `Float16` is not a type that exists
        // on the Intel half of a universal build. Sixteen bits of unorm is more
        // precision than a 256-texel ramp of a hue can use.
        var colours = (0..<size).map { index -> (Float, Float, Float) in
            balanced(linearColour(atHue: Float(index) / Float(size) * 360))
        }
        let peak = colours.reduce(Float(0)) { max($0, max($1.0, max($1.1, $1.2))) }
        if peak > 0 {
            colours = colours.map { ($0.0 / peak, $0.1 / peak, $0.2 / peak) }
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Unorm, width: size, height: 1, mipmapped: false)
        descriptor.usage = .shaderRead
        // Shared, and written once. The alternative is a staging buffer and a blit
        // for one kilobyte.
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        texture.label = "hue palette"

        var texels = [UInt16](repeating: 0, count: size * 4)
        for index in 0..<size {
            func quantise(_ value: Float) -> UInt16 {
                UInt16((min(max(value, 0), 1) * 65535).rounded())
            }
            texels[index * 4 + 0] = quantise(colours[index].0)
            texels[index * 4 + 1] = quantise(colours[index].1)
            texels[index * 4 + 2] = quantise(colours[index].2)
            texels[index * 4 + 3] = 65535
        }

        texels.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, size, 1),
                            mipmapLevel: 0,
                            withBytes: raw.baseAddress!,
                            bytesPerRow: size * 4 * MemoryLayout<UInt16>.stride)
        }
        return texture
    }

    /// The ramp itself, interpolated in LINEAR radiance rather than in sRGB code
    /// values. Blending two encoded colours halfway gives a midpoint that is too
    /// dark by about a fifth, and on a ramp with nine anchors that is nine dark
    /// bands the eye reads as banding in the palette.
    static func linearColour(atHue hue: Float) -> (Float, Float, Float) {
        let wrapped = hue.truncatingRemainder(dividingBy: 360)
        let position = wrapped < 0 ? wrapped + 360 : wrapped

        var lower = anchors[0]
        var upper = anchors[anchors.count - 1]
        for index in 1..<anchors.count where anchors[index].hue >= position {
            lower = anchors[index - 1]
            upper = anchors[index]
            break
        }

        let span = max(upper.hue - lower.hue, 0.0001)
        let blend = min(max((position - lower.hue) / span, 0), 1)
        let a = srgbToLinear(lower.hex)
        let b = srgbToLinear(upper.hex)
        return (a.0 + (b.0 - a.0) * blend,
                a.1 + (b.1 - a.1) * blend,
                a.2 + (b.2 - a.2) * blend)
    }

    private static func balanced(_ colour: (Float, Float, Float)) -> (Float, Float, Float) {
        let luminance = 0.2126 * colour.0 + 0.7152 * colour.1 + 0.0722 * colour.2
        guard luminance > 0.0001 else { return colour }
        let gain = pow(targetLuminance / luminance, luminanceFlattening)
        return (colour.0 * gain, colour.1 * gain, colour.2 * gain)
    }

    /// The real piecewise sRGB transfer function, matching
    /// `LPBackground::srgbToLinear`.
    static func srgbToLinear(_ hex: UInt32) -> (Float, Float, Float) {
        func channel(_ shift: UInt32) -> Float {
            let encoded = Float((hex >> shift) & 0xFF) / 255
            return encoded <= 0.04045
                ? encoded / 12.92
                : pow((encoded + 0.055) / 1.055, 2.4)
        }
        return (channel(16), channel(8), channel(0))
    }
}
