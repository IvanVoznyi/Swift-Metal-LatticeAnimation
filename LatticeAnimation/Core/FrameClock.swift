import Foundation
import QuartzCore
import os

/// How the clock tracks the display.
///
/// These are the only numbers in the project that are NOT in `LPBridge.h`, and
/// the reason is a real one rather than an exception: the clock never reaches
/// the GPU. Not one of these values is read by a shader, so putting them in the
/// shared contract would be claiming a coupling that does not exist.
enum Timing {
    /// How fast the tracked interval and lead follow a new observation.
    static let intervalTracking = 0.10
    static let phaseTracking = 0.10
    /// How far out of step things have to get before the clock stops easing and
    /// snaps. Measured in frames.
    static let resyncFrames = 4.0
    /// Samples outside this range are not cadence, they are a stall or a glitch.
    static let minFrameInterval = 1.0 / 240.0
    static let maxFrameInterval = 1.0 / 20.0
}

/// The last time a frame actually reached the screen.
///
/// Metal reports that from `MTLDrawable.addPresentedHandler`, which fires on its
/// own thread, so the value has to cross into the render thread somehow. A lock
/// around a single `Double` is the whole mechanism: the render thread reads it
/// once a frame and never waits on anything that does real work. `Sendable` for
/// real — the one stored property is an immutable `let`, and the value it guards
/// lives *inside* the lock, so there is no way to reach it unguarded.
final class PresentationClock: Sendable {
    private let value = OSAllocatedUnfairLock<CFTimeInterval>(initialState: 0)

    /// `presentedTime` is zero for a drawable that was never shown — a frame
    /// dropped on a resize, say — and passing that on would look like a stall.
    func record(_ presented: CFTimeInterval) {
        guard presented > 0 else { return }
        value.withLock { if presented > $0 { $0 = presented } }
    }

    var latest: CFTimeInterval { value.withLock { $0 } }
}

/// Frame timestamps that follow the display, not the draw call.
///
/// `draw` is called once per vsync, but *when* within that vsync varies — the
/// display link fires, the run loop dispatches, other work intervenes. Feeding
/// `CACurrentMediaTime()` straight into the animation hands all of that wobble
/// to the picture.
///
/// It matters more here than it looks, and the reason is that every pulse in
/// this project is a CLOSED FORM of the clock. There is no integration to
/// average the jitter away: a timestamp two milliseconds early puts every pulse
/// on screen two milliseconds along its path, all of them at once, and the eye
/// reads a whole frame of coherent displacement as a stutter far more readily
/// than it reads one wire moving oddly. A closed-form animation is exactly as
/// smooth as the clock it is given and no smoother.
///
/// Handing out evenly spaced timestamps instead is right only if frames are
/// evenly *displayed*, and they are not. So the renderer feeds back
/// `MTLDrawable.presentedTime` and each tick anchors to the frame that actually
/// reached the screen, offset by a learned lead. Motion between two ticks is
/// then exactly the interval those two frames were displayed for. What stays
/// smoothed is the lead — a constant offset is invisible, so only its wobble
/// matters — and a stall resynchronises hard rather than crawling back.
struct FrameClock {
    private var time: CFTimeInterval = 0
    private var lastSample: CFTimeInterval = 0
    private var interval: CFTimeInterval
    private var started = false

    private var lastPresented: CFTimeInterval = 0
    /// The presentation this clock is currently anchored to, so a tick with no
    /// new frame on screen can tell that it has nothing to anchor to.
    private var anchor: CFTimeInterval = 0
    private var lead: CFTimeInterval = 0
    private var haveLead = false

    init(refreshRate: Int) {
        interval = 1.0 / Double(max(refreshRate, 1))
    }

    /// Called from the drawable's presented handler, off the render thread's
    /// timeline — `Renderer` funnels it back in before the next `tick`.
    mutating func observePresented(_ presented: CFTimeInterval) {
        guard presented > lastPresented else { return }
        // The real display cadence, which is the thing worth tracking. A frame
        // that missed its deadline shows up here as a longer interval, where
        // sampling the draw call would have hidden it.
        if lastPresented > 0 {
            trackInterval(presented - lastPresented)
        }
        lastPresented = presented
    }

    /// The timestamp this frame should be drawn for.
    mutating func tick(now: CFTimeInterval) -> CFTimeInterval {
        guard started else {
            started = true
            time = now
            lastSample = now
            return now
        }

        // Until a frame has actually been presented there is nothing better to
        // go on, so fall back to the draw call. This is the first frame or two,
        // and on iOS it is every frame — `presentedTime` is macOS only.
        guard lastPresented > 0 else {
            trackInterval(now - lastSample)
            lastSample = now
            time += interval
            let error = now - time
            if abs(error) > interval * Timing.resyncFrames {
                time = now
            } else {
                time += error * Timing.phaseTracking
            }
            return time
        }
        lastSample = now

        // Nothing new on screen since the last tick — extrapolate, so the pulses
        // keep moving rather than freezing for a frame.
        guard lastPresented > anchor else {
            time += interval
            return time
        }

        // Anchor straight to the frame that just landed, offset by a *learned*
        // lead. Two consecutive ticks are then separated by exactly the interval
        // those two frames were displayed for, which is the entire point: a
        // frame held on screen half again as long advances the pulses half again
        // as far, so their speed is constant in the only time base the eye has.
        //
        // The lead's *value* is arbitrary — a constant offset is invisible, and
        // it absorbs however many frames deep the pipeline happens to be. Only
        // its wobble would show, and that is what the low-pass removes.
        if anchor > 0 {
            trackInterval(lastPresented - anchor)
        }
        let observed = time - lastPresented
        if haveLead {
            // A stall shows up as a lead nothing like the steady one; take the
            // new reality rather than crawling to it over hundreds of frames.
            if abs(observed - lead) > interval * Timing.resyncFrames {
                lead = interval
            } else {
                lead += (observed - lead) * Timing.intervalTracking
            }
        } else {
            lead = max(observed, interval)
            haveLead = true
        }
        anchor = lastPresented
        time = lastPresented + lead
        return time
    }

    private mutating func trackInterval(_ sample: CFTimeInterval) {
        guard sample > Timing.minFrameInterval,
              sample < Timing.maxFrameInterval else { return }
        interval += (sample - interval) * Timing.intervalTracking
    }
}
