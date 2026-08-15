import Foundation
import os
import MetalKit
import QuartzCore

/// Drives the frame: advances the clock, rebuilds the maze if it has to, works
/// out where the light is, draws it, blooms it and puts it on screen.
///
/// The per-frame CPU work is a couple of dozen scalars and five `setBytes` calls.
/// There is no array, no scratch buffer, no allocation and — this is the unusual
/// one — no GPU-to-CPU synchronisation anywhere. The renderer does not know how
/// many spans the maze has; every dispatch is sized by the viewport or by a
/// compile-time capacity, and the kernels read the counts out of a buffer
/// themselves. That constancy is the point: the GPU cost of a frame is nearly
/// identical whatever the pulses happen to be doing, and constancy is what
/// smoothness actually needs.
///
/// ── What a frame is, in order ────────────────────────────────────────────
///   1. rebuild the maze's topology, if the seed or the grid's shape changed
///   2. re-place it in pixels, if the drawable changed size
///   3. re-bin it into tiles, if either of the above happened
///   4. resolve every span's illumination from the clock
///   5. draw the tiles into the HDR scene
///   6. prefilter and downsample five times
///   7. one triangle: background, bloom, tone map, vignette, grain, dither
///
/// Steps one to six share ONE compute encoder. Dispatches inside a compute
/// encoder run in submission order and its resources are hazard-tracked, so every
/// dependency in that list is enforced by the encoder itself. There is no barrier
/// to place, no fence to signal and no event to wait on, and adding any of them
/// would only be documentation written in the wrong language.
final class Renderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    /// ONE queue. Everything is submitted in order on it, which is the entire
    /// cross-frame safety argument for bin buffers that a resize rewrites in place
    /// while older frames may still be reading them. See `LatticeField`.
    private let frameQueue: MTLCommandQueue

    private let field: LatticeField
    private let textures: LatticeTextures
    private let palette: MTLTexture

    private let buildPass: LatticeBuildPass
    private let binningPass: BinningPass
    private let runnerPass: RunnerPass
    private let illuminationPass: IlluminationPass
    private let rasterPass: RasterPass
    private let compositePass: CompositePass

    /// The settings, behind a lock.
    ///
    /// They are written from the main actor — a slider moving — and read on
    /// whichever thread the display link hands `draw` to. Two plain properties
    /// would be a data race on every frame that happens to coincide with a drag,
    /// and the failure would be a torn struct rather than a crash, which is worse
    /// to find.
    ///
    /// **`OSAllocatedUnfairLock` rather than a class around an `NSLock`.** It
    /// owns the state it guards, so the state cannot be reached without taking
    /// the lock and the whole thing is `Sendable` by construction — where the
    /// hand-rolled box had to be `@unchecked Sendable`, which is a promise to the
    /// compiler rather than a fact it can check. The one `@unchecked` in the
    /// project is gone with it.
    private struct Settings: Sendable {
        var params: LatticeParams
        var options: RenderOptions
    }
    private let settings: OSAllocatedUnfairLock<Settings>

    /// What the maze on the GPU was built for.
    ///
    /// Two keys, not one, because the two halves of the build have different
    /// triggers. The topology is a function of the seed and the grid's SHAPE; the
    /// pixel placement is a function of the pitch and the origin. A window being
    /// dragged changes the second on every frame and the first almost never.
    private struct TopologyKey: Equatable {
        var seed: UInt32
        /// Every layer's column and row count, hashed. The pitch is deliberately
        /// NOT here — it changes on every frame of a window drag and the maze
        /// does not depend on it.
        ///
        /// A hash rather than the numbers themselves because collecting them
        /// meant a heap array on every frame, and what the key is asked is only
        /// whether the shape changed.
        var shape: UInt64
    }
    private var builtTopology: TopologyKey?
    private var placedGeometry: LatticeGeometry?

    private var frameClock: FrameClock
    /// Filled in by the drawable's presented handler; drained once a frame.
    private let presentation = PresentationClock()
    private var lastFrameTime: CFTimeInterval?

    /// The ANIMATION's clock, which is not the wall clock.
    ///
    /// Accumulated from the frame delta times `timeScale` rather than computed as
    /// `elapsed x timeScale`, so changing the speed changes what happens NEXT
    /// instead of teleporting the picture to where it would have been had the new
    /// speed always applied. At a scale of 1 the two are identical, which is what
    /// a render from a stated time relies on.
    private var animationSeconds: Double = 0

    /// A `var` because the panel can change under a running renderer — the
    /// window moves to another monitor, or the view finally gets a window and the
    /// rate guessed at construction turns out to be wrong. See `LatticeView`.
    private var refreshInterval: Double

    /// Keeps the CPU from running more than a couple of frames ahead of the GPU,
    /// so a stall shows up as a stall rather than as unbounded latency.
    private let inFlight = DispatchSemaphore(value: 3)

    /// Made once and handed to Metal every frame, rather than written inline at
    /// the call site. A closure that captures anything needs a heap box, and one
    /// written inline in `draw` is a fresh box every frame.
    private var signalInFlight: MTLCommandBufferHandler = { _ in }
    #if os(macOS)
    /// macOS only, and the guard is not decoration: `presentedTime` does not exist
    /// on iOS. Hoisting this closure out of the `#if` at the call site is exactly
    /// how an iOS build gets broken, because the body comes with it.
    private var recordPresented: MTLDrawablePresentedHandler = { _ in }
    #endif

    /// Main-actor because the `view` initialiser reads the view's own
    /// configuration to build pipelines that have to agree with it. `draw(in:)` is
    /// deliberately NOT isolated: it runs on whichever thread the display link
    /// hands it, and everything it touches is either its own or behind a lock.
    @MainActor
    convenience init?(view: MTKView, params: LatticeParams, options: RenderOptions) {
        guard let device = view.device ?? MTLCreateSystemDefaultDevice() else { return nil }
        self.init(device: device,
                  drawableFormat: view.colorPixelFormat,
                  refreshRate: view.preferredFramesPerSecond,
                  params: params, options: options)
    }

    /// The designated one. Takes the three things it needs from a drawable rather
    /// than the drawable itself, so a renderer can be built without a view — the
    /// dependency is on a pixel format, a size and a refresh rate, not on AppKit.
    init?(device: MTLDevice, drawableFormat: MTLPixelFormat, refreshRate: Int,
          params: LatticeParams, options: RenderOptions) {
        guard let queue = device.makeCommandQueue(),
              let field = LatticeField(device: device),
              let palette = PaletteLUT.makeTexture(device: device),
              let buildPass = LatticeBuildPass(device: device),
              let binningPass = BinningPass(device: device),
              let runnerPass = RunnerPass(device: device),
              let illuminationPass = IlluminationPass(device: device),
              let rasterPass = RasterPass(device: device),
              let compositePass = CompositePass(device: device,
                                                drawableFormat: drawableFormat)
        else { return nil }

        self.device = device
        self.frameQueue = queue
        self.field = field
        self.textures = LatticeTextures(device: device)
        self.palette = palette
        self.buildPass = buildPass
        self.binningPass = binningPass
        self.runnerPass = runnerPass
        self.illuminationPass = illuminationPass
        self.rasterPass = rasterPass
        self.compositePass = compositePass
        self.settings = OSAllocatedUnfairLock(
            initialState: Settings(params: params, options: options))

        self.frameClock = FrameClock(refreshRate: refreshRate)
        self.refreshInterval = 1.0 / Double(max(refreshRate, 1))
        super.init()

        // After `super.init`, because they capture values this object owns.
        signalInFlight = { [inFlight] _ in inFlight.signal() }
        #if os(macOS)
        recordPresented = { [presentation] presented in
            presentation.record(presented.presentedTime)
        }
        #endif
    }

    // MARK: - Settings

    func apply(_ params: LatticeParams) {
        settings.withLock { $0.params = params }
    }

    func apply(_ options: RenderOptions) {
        settings.withLock { $0.options = options }
    }

    /// The display this renderer is presenting to changed what it can do.
    ///
    /// Only the minimum present duration is reset. `FrameClock` tracks the
    /// cadence it observes and will follow the new panel within a few frames,
    /// and reseeding it here would jolt a clock that is already converging.
    func apply(refreshRate: Int) {
        refreshInterval = 1.0 / Double(max(refreshRate, 1))
    }


    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        inFlight.wait()

        let pixelWidth = Int(view.drawableSize.width)
        let pixelHeight = Int(view.drawableSize.height)
        guard pixelWidth > 0, pixelHeight > 0,
              let drawable = view.currentDrawable,
              let drawableTarget = view.currentRenderPassDescriptor
        else {
            inFlight.signal()
            return
        }

        let (params, options) = settings.withLock { ($0.params, $0.options) }

        // ── The clocks ───────────────────────────────────────────────────
        frameClock.observePresented(presentation.latest)
        let now = frameClock.tick(now: CACurrentMediaTime())
        let frameDelta = min(max(now - (lastFrameTime ?? now), 0), 0.25)
        lastFrameTime = now
        animationSeconds += frameDelta * Double(max(params.timeScale, 0))
        // Reduced so a `float` keeps its resolution indefinitely. Nothing here
        // loops, so the wrap is visible only as every pulse being re-rolled at
        // once — an hour and eight minutes apart, on a background.
        animationSeconds = animationSeconds
            .truncatingRemainder(dividingBy: DrawSettings.clockWrapSeconds)

        guard let command = frameQueue.makeCommandBuffer() else {
            inFlight.signal()
            return
        }
        command.label = "lattice pulse frame"
        command.addCompletedHandler(signalInFlight)

        guard encode(into: drawableTarget, pixelWidth: pixelWidth, pixelHeight: pixelHeight,
                     timeSeconds: Float(animationSeconds), params: params,
                     options: options, command: command)
        else {
            inFlight.signal()
            return
        }

        #if os(macOS)
        // macOS only, and not by choice: `addPresentedHandler` and `presentedTime`
        // have no iOS counterpart. Without them the frame clock falls back to
        // timing the draw call, which is what it does on iOS.
        drawable.addPresentedHandler(recordPresented)
        // Pin the cadence so a ProMotion panel holds its rate instead of drifting
        // between two of them, which reads as a periodic stutter.
        command.present(drawable, afterMinimumDuration: refreshInterval)
        #else
        command.present(drawable)
        #endif
        command.commit()
    }

    // MARK: - The frame

    /// Everything between a command buffer and a finished picture.
    ///
    /// Separate from `draw(in:)` so that what a frame IS stays one description:
    /// a pure function of `(seed, size, time)`, with the drawable and the display
    /// link supplied around it rather than woven through it.
    ///
    /// Returns false when the drawable is a size the bin buffers are not sized for
    /// and the frame has to be skipped.
    @discardableResult
    func encode(into target: MTLRenderPassDescriptor,
                pixelWidth: Int, pixelHeight: Int, timeSeconds: Float,
                params: LatticeParams, options: RenderOptions,
                command: MTLCommandBuffer) -> Bool {
        guard textures.resizeIfNeeded(width: pixelWidth, height: pixelHeight),
              let scene = textures.scene
        else { return false }

        var frame = LatticeFrame.make(pixelWidth: pixelWidth, pixelHeight: pixelHeight,
                                      timeSeconds: timeSeconds,
                                      params: params, options: options)

        let topologyKey = TopologyKey(
            seed: params.seed,
            shape: frame.geometry.layers.shapeHash)
        let topologyChanged = builtTopology != topologyKey
        let geometryChanged = placedGeometry != frame.geometry

        guard let encoder = command.makeComputeCommandEncoder() else { return false }
        encoder.label = "lattice"

        if topologyChanged || geometryChanged {
            buildPass.encode(&frame, field: field, in: encoder)
            binningPass.encode(&frame, field: field, in: encoder)
        }
        runnerPass.encode(&frame, field: field, in: encoder)
        illuminationPass.encode(&frame, field: field, palette: palette, in: encoder)
        rasterPass.encode(&frame, field: field, destination: scene, in: encoder)
        compositePass.encodeBloom(&frame, textures: textures, in: encoder)
        encoder.endEncoding()

        compositePass.encodeComposite(&frame, textures: textures,
                                      into: target, in: command)

        builtTopology = topologyKey
        placedGeometry = frame.geometry
        return true
    }
}
