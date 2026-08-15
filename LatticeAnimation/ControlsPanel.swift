import SwiftUI

/// The controls, and deliberately not many of them.
///
/// Every slider here changes a uniform. Nothing on this panel can change a
/// capacity, a sigma or a bin size — those are measured numbers that live in
/// `LPBridge.h`, and putting a slider on one would be inviting someone to
/// discover by hand what a comment already says.
struct ControlsPanel: View {
    @Binding var params: LatticeParams
    @Binding var options: RenderOptions
    /// Not part of `RenderOptions`: that is what the RENDERER draws, and the
    /// greeting is a SwiftUI overlay the renderer knows nothing about. Putting it
    /// there would claim a coupling that does not exist.
    @Binding var greetingVisible: Bool
    /// Closing the panel is the panel's own job. It used to be the floating
    /// button's, which was set to zero opacity and no hit testing while the panel
    /// was open — so there was nothing on screen that could put it away again.
    var close: () -> Void

    var body: some View {
        // The header stays put and the controls scroll under it. There are
        // seventeen of them now, which is taller than the 520 pt minimum window,
        // and a panel that runs off the bottom of a short window hides whichever
        // control was added last.
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("LatticePulse").font(.system(size: 12, weight: .semibold))
                Spacer()
                Button("Reseed") { params.seed = UInt32.random(in: 1...UInt32.max) }
                    .font(.system(size: 11))
                    .buttonStyle(.bordered)
                Button(action: close) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .semibold))
                        .frame(width: 18, height: 18)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .keyboardShortcut("c", modifiers: [])
                .help("Hide the controls (C or Escape)")

                // Escape as well, and it needs its own button because a view
                // takes one `keyboardShortcut`. This one is zero-size on purpose;
                // if a future SwiftUI declines to register a shortcut for an
                // invisible button, C still closes the panel from the button
                // above, which is the one that is actually on screen.
                Button(action: close) { Color.clear }
                    .buttonStyle(.plain)
                    .frame(width: 0, height: 0)
                    .keyboardShortcut(.cancelAction)
                    .accessibilityHidden(true)
            }

            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 10) {
            slider("Cell density", value: $params.gridDensity, range: 0.4...4)
            // A share of the board, so it is shown as a percentage. The stored
            // value is the fraction — the shader wants that, and rounding a
            // percentage back to one at every frame would be a conversion in the
            // wrong place.
            percent("Grid gaps", value: $params.gridGapShare,
                    range: LatticeGrid.gapShareMinimum...LatticeGrid.gapShareMaximum)
            slider("Gap drift", value: $params.gridGapScale, range: 0.2...4)
            // ── The population, four independent counts ──────────────
            // A count each, not a share of one total. Shares were what this used
            // to be, and raising the long runners lowered every other class's
            // presence on the board whether that was wanted or not. Four times
            // the per-class maximum IS the pool's capacity, so nothing here is
            // ever clamped against anything else and there is no master slider
            // to couple them again.
            HStack {
                Text("Runners").font(.system(size: 10, weight: .semibold))
                Spacer()
                Text("\(params.runnerCounts.reduce(0, +)) total")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .padding(.top, 2)
            counter("Extra-short", value: $params.runnerCountTiny,
                    range: 0...Float(RunnerPool.countMaximum))
            counter("Short", value: $params.runnerCountShort,
                    range: 0...Float(RunnerPool.countMaximum))
            counter("Medium", value: $params.runnerCountMedium,
                    range: 0...Float(RunnerPool.countMaximum))
            counter("Long", value: $params.runnerCountLong,
                    range: 0...Float(RunnerPool.countMaximum))

            slider("Speed", value: $params.runnerSpeedScale, range: 0.1...3)
            slider("Radiance", value: $params.runnerRadianceScale, range: 0...3)
            slider("Hue sweep", value: $params.hueSweepScale, range: 0...2)
            slider("Sparkle", value: $params.sparkleStrength, range: 0...2)
            slider("Glow", value: $params.glowScale, range: 0...3)
            slider("Bloom", value: $params.bloomIntensity, range: 0...1.5)
            slider("Exposure", value: $params.exposure, range: 0.2...3)
            slider("Time", value: $params.timeScale, range: 0...3)

            Divider().opacity(0.4)

            Toggle("Bloom", isOn: $options.bloomEnabled)
            Toggle("Aberration", isOn: $options.aberrationEnabled)
            Toggle("Edge blur", isOn: $options.edgeBlurEnabled)
            Toggle("Hello World!", isOn: $greetingVisible)
                // T, but only while this panel is open — a shortcut belongs to a
                // view, and a view that is not in the tree registers nothing. The
                // panel's own C works from either state because there are two
                // real buttons to hang it on, one per state; there is no such
                // pair here, and a zero-size button carrying the shortcut is a
                // mechanism I would rather not rely on for a convenience.
                .keyboardShortcut("t", modifiers: [])
                .help("Show the greeting (T, while these controls are open)")
                }
                // Room for the scroll indicator, so a slider's value is never
                // under it.
                .padding(.trailing, 4)
            }
            .scrollIndicators(.automatic)
        }
        .font(.system(size: 11))
        .toggleStyle(.switch)
        .controlSize(.mini)
        .padding(14)
        .frame(width: 250)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private func percent(_ title: String, value: Binding<Float>,
                         range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack {
                Text(title)
                Spacer()
                Text("\(Int((value.wrappedValue * 100).rounded()))%")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range, step: 0.01)
        }
    }

    private func counter(_ title: String, value: Binding<Float>,
                         range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack {
                Text(title)
                Spacer()
                Text("\(Int(value.wrappedValue.rounded()))")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range, step: 5)
        }
    }

    private func slider(_ title: String, value: Binding<Float>,
                        range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: "%.2f", value.wrappedValue))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
        }
    }
}

#Preview {
    ControlsPanel(params: .constant(LatticeParams()),
                  options: .constant(RenderOptions()),
                  greetingVisible: .constant(true),
                  close: {})
        .padding()
}
