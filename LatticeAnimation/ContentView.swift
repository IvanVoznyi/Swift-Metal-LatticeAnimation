import SwiftUI

struct ContentView: View {
    @State private var params = LatticeParams()
    @State private var options = RenderOptions()
    @State private var controlsVisible = false
    /// The greeting over the middle of the board. On by default, because a
    /// control for something invisible is a control nobody finds.
    @State private var greetingVisible = true

    var body: some View {
        ZStack(alignment: .topTrailing) {
            LatticeView(params: params, options: options)
                .ignoresSafeArea()

            // ── The greeting ─────────────────────────────────────────────
            // A SwiftUI overlay rather than anything drawn by Metal, which is
            // what keeps it out of a headless render: that path goes straight
            // through `Renderer` and never builds this view, so the
            // reproducibility the whole project rests on is untouched by it.
            //
            // `.allowsHitTesting(false)` because it covers the middle of the
            // window and has nothing to click — without it the text would eat
            // drags on whatever ends up underneath.
            if greetingVisible {
                Text("Hello World!")
                    .font(.system(size: 76, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white)
                    // The board runs bright yellow through deep blue, so neither
                    // a light nor a dark fill is legible everywhere. A soft dark
                    // shadow under white type is, and it costs no layout.
                    .shadow(color: .black.opacity(0.55), radius: 18, y: 2)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }

            if controlsVisible {
                ControlsPanel(params: $params, options: $options,
                              greetingVisible: $greetingVisible,
                              close: toggleControls)
                    .padding(16)
                    .transition(.move(edge: .trailing).combined(with: .opacity))
            } else {
                // Only while the panel is hidden. It used to stay in the tree with
                // zero opacity and hit testing off, which meant the only control
                // that could put the panel away was invisible AND unclickable —
                // once the panel was open it stayed open. Closing is the panel's
                // own job now; this button only opens.
                Button(action: toggleControls) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 13, weight: .semibold))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.plain)
                .background(.ultraThinMaterial, in: Circle())
                .padding(16)
                .opacity(0.55)
                .transition(.opacity)
                // C hangs off this button rather than off a hidden one. Only one
                // of the two buttons is ever in the tree, so the same key can
                // belong to both without a conflict — and it belongs to something
                // real and visible either way, which a zero-size button with a
                // shortcut does not.
                .keyboardShortcut("c", modifiers: [])
                .help("Show the controls (C)")
            }
        }
        .background(.black)
        #if os(macOS)
        .frame(minWidth: 900, minHeight: 520)
        #endif
    }

    private func toggleControls() {
        withAnimation(.easeOut(duration: 0.18)) { controlsVisible.toggle() }
    }
}

#Preview {
    ContentView()
}
