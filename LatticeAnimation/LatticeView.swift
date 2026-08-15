import MetalKit
import SwiftUI

#if os(macOS)
import AppKit
typealias PlatformViewRepresentable = NSViewRepresentable
#else
import UIKit
typealias PlatformViewRepresentable = UIViewRepresentable
#endif

/// The picture's surface: an `MTKView` and nothing else.
///
/// There is deliberately no gesture handling. The lattice fills the frame at
/// every size and there is no camera to move, so every input path would only be
/// another way for a scroll event mid-frame to compete with the display link.
struct LatticeView: PlatformViewRepresentable {
    var params: LatticeParams
    var options: RenderOptions

    final class Coordinator {
        var renderer: Renderer?
    }
    func makeCoordinator() -> Coordinator { Coordinator() }

    /// What the panel THIS VIEW is on can actually do.
    ///
    /// **Asked of the view's own screen rather than of a global one.** `UIScreen`
    /// `.main` is deprecated in iOS 26 and `NSScreen.main` was always the wrong
    /// question on a machine with two monitors: what matters is the panel the
    /// window is actually on, and a 120 Hz answer taken from a different screen
    /// is worse than no answer.
    ///
    /// The view has no window until it is in the hierarchy, so at construction
    /// this falls back to a connected scene and the real value is applied again
    /// from `update(_:)` once there is a window — see the note there.
    ///
    /// On iOS this reads 120 on a ProMotion device only because
    /// `CADisableMinimumFrameDuration` is `true` in the Info.plist. Without that
    /// key the system caps the display link at 60 no matter what is asked for
    /// here, and the symptom is a picture that is perfectly smooth and half the
    /// rate it should be — which is very easy to miss. See `project.yml`.
    @MainActor
    static func displayRefreshRate(for view: MTKView?) -> Int {
        #if os(macOS)
        let screen = view?.window?.screen ?? NSScreen.main
        return max(60, screen?.maximumFramesPerSecond ?? 60)
        #else
        if let screen = view?.window?.windowScene?.screen {
            return max(60, screen.maximumFramesPerSecond)
        }
        // No window yet. Any connected scene's screen is a better guess than a
        // hard-coded 60, and `update(_:)` corrects it the moment there is one.
        let scene = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first
        return max(60, scene?.screen.maximumFramesPerSecond ?? 60)
        #endif
    }

    @MainActor
    private func makeView(_ coordinator: Coordinator) -> MTKView {
        let view = MTKView()
        view.device = MTLCreateSystemDefaultDevice()
        // ── sRGB, and it is not a detail ─────────────────────────────────
        // Everything upstream works in LINEAR radiance, because a pixel is a SUM
        // of overlapping wire profiles and adding light is only meaningful in
        // linear. The composite tone maps and hands back a linear value — which a
        // plain `bgra8Unorm` drawable would put on screen unchanged, i.e. would
        // display a linear number as though it were already sRGB-encoded.
        //
        // The bright end survives that, which is why it takes a while to notice.
        // The shadows do not, and this picture is almost entirely shadows: the
        // four background corners are all under code value 0x31, and shown
        // uncorrected they collapse to very nearly the same black. No amount of
        // tuning those four hex values fixes it, because the fault is in the
        // transfer function and not in the value.
        //
        // The encode is done explicitly in `fragment_composite` rather than by an
        // `_srgb` drawable, so that grain and dither can be applied after it —
        // see `ToneMapping::encodeSRGB`. Hence a plain format here.
        // Set before the renderer builds its pipelines against it.
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = LatticeView.displayRefreshRate(for: view)
        view.framebufferOnly = true
        // The drawable receives one triangle with no depth and no interior edge.
        // Nothing here is antialiased by multisampling: a wire is an analytic
        // Gaussian evaluated per pixel, which is already the exact answer rather
        // than an average of point samples of it.
        view.sampleCount = 1
        view.depthStencilPixelFormat = .invalid
        let renderer = Renderer(view: view, params: params, options: options)
        coordinator.renderer = renderer
        view.delegate = renderer
        return view
    }

    /// **The refresh rate is re-applied here, not just at construction.** The
    /// view has no window when it is made, so the rate taken then is a guess from
    /// whatever scene happened to be connected. This runs after the view is in
    /// the hierarchy, so it is the first point at which the real panel can be
    /// asked — and it also covers a window being dragged to a different monitor.
    ///
    /// `FrameClock` tracks the cadence it actually observes and would converge on
    /// its own, but two things will not: `preferredFramesPerSecond`, which caps
    /// the display link at whatever it was told, and the renderer's minimum
    /// present duration. Both have to be corrected explicitly.
    @MainActor
    private func update(_ view: MTKView, _ coordinator: Coordinator) {
        let rate = LatticeView.displayRefreshRate(for: view)
        if view.preferredFramesPerSecond != rate {
            view.preferredFramesPerSecond = rate
            coordinator.renderer?.apply(refreshRate: rate)
        }
        coordinator.renderer?.apply(params)
        coordinator.renderer?.apply(options)
    }

    #if os(macOS)
    func makeNSView(context: Context) -> MTKView { makeView(context.coordinator) }
    func updateNSView(_ view: MTKView, context: Context) {
        update(view, context.coordinator)
    }
    #else
    func makeUIView(context: Context) -> MTKView { makeView(context.coordinator) }
    func updateUIView(_ view: MTKView, context: Context) {
        update(view, context.coordinator)
    }
    #endif
}
