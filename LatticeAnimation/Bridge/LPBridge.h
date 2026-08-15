//
//  LPBridge.h
//  The single contract shared by Swift and Metal.
//
//  Included from Swift through LP-Bridging-Header.h and from every .metal source
//  directly, so a struct layout or a magic number can never drift between the
//  two languages. Swift re-exports the numeric macros through the namespace enums
//  in Core/Constants.swift; nothing in either language should spell one of these
//  values out again.
//
//  Every numeric constant is a plain `#define` with an unsuffixed literal: the
//  Clang importer maps those to Swift `Double`/`Int32`, and MSL treats an
//  unsuffixed floating literal as `float`. A `static const` at file scope would
//  not survive the trip (MSL requires an address-space qualifier).
//
//  THREE INDEX SPACES, AND KEEPING THEM APART IS MOST OF THE BUILD.
//  CELL space is the axis-aligned grid; cell `(cx, cy)` holds at most one
//  diagonal. VERTEX space is the grid's corners, one more in each direction, and
//  it is where paths turn. DIRECTED HALF-EDGE space is the traversal: `2c + k`
//  means "walk cell c's diagonal, arriving at its endpoint k". Every walk in this
//  project is expressed in the third, and the conversions live in exactly one
//  place per language — `LatticeSpace` in Swift, `namespace LatticeTopology` in
//  MSL, which is the one place they may disagree and so the one place to look
//  when the picture argues with the numbers.
//

#ifndef LPBridge_h
#define LPBridge_h

#ifndef __METAL_VERSION__
#include <simd/simd.h>
#endif

// ─── The picture, in one paragraph ────────────────────────────────────────
// A LATTICE OF LIGHT: a dark grid of 45-degree wires, always faintly visible,
// with rainbow pulses running along them and blooming as they pass.
//
// ── The idea the whole build rests on ─────────────────────────────────────
//
// **The lattice never moves, so it is built once and never touched again.**
//
// That is a measurement, not a simplification. A fixed two-pixel column and a
// fixed two-pixel row sampled across all three hundred frames of the reference
// produce perfectly horizontal slit-scan streaks — no translation, no zoom, no
// rotation — and a temporal average over the whole clip resolves the complete
// wire mesh sharply, which cannot happen if the geometry drifts by even a pixel.
//
// Everything follows from taking that seriously. Cells, vertex pairings, paths,
// spans and tile bins are all pure functions of `(seed, drawableSize)`, so they
// are computed on a reseed or a resize and read unchanged for every frame in
// between. What is left per frame is only where the light is — and even that is
// closed-form rather than integrated, so a frame is a pure function of its clock
// and needs no warm-up to arrive at.
//
// The costs that design removes are the ones that actually hurt: no per-frame
// atomics, no per-frame sort, no pulse state to carry across frames, no respawn
// bookkeeping, and a frame time that barely varies with what the picture happens
// to be doing. Constancy is what smoothness needs, and it is cheaper to get by
// not doing the work than by doing it fast.

// ─── The lattice ──────────────────────────────────────────────────────────

// The cell pitch is the SHORTER viewport dimension divided by this.
//
// **5.44, and it is measured by autocorrelation rather than by counting.**
// A single row of a 3840 x 2160 frame of the reference, autocorrelated over lags
// from 60 to 900 px, peaks at lag 397 — in the left half of the frame and in the
// right half independently, and in the temporal average as well as in a single
// frame. 2160 / 397 = 5.44.
//
// The first version of this file said 14, and it was wrong by a factor of two
// and a half. That number came from peak-spacing on the 898 px clip, where the
// smallest reliable spacing was 18.5 px — but 18.5 is 397 x (898/3840) / 5, a
// HARMONIC of the real period rather than the period. Counting peaks finds
// whichever harmonic is cleanest; autocorrelation finds the fundamental, and it
// is the right tool for this measurement.
//
// Dividing the SHORTER dimension rather than the width is what makes the
// composition survive a portrait window: the wire density then reads the same
// whichever way the frame is turned, where dividing the width would give a tall
// window a lattice fine enough to alias.
#define LP_LATTICE_PITCH_DIVISOR         5.44

// ─── The layers ───────────────────────────────────────────────────────────

// How many lattices are stacked, and the pitch ratio between them.
//
// **The reference is not one mesh, it is several at different scales.** Layer 0
// has the measured 397 px pitch; each layer after it halves that. Two things say
// so. Autocorrelating a row of a 4K frame gives peaks at BOTH 397 and 794 with
// comparable strength, and a single lattice's harmonic is normally weaker than
// its fundamental rather than stronger. And overlaying a 198 px grid on a native
// crop shows whole regions whose segments span one 198 cell next to regions
// whose segments span two — which is not something one lattice can do.
//
// **Set to ONE for now, deliberately.** With a complete grid rather than a random
// maze, a second layer at half the pitch is very nearly redundant — its lattice
// contains the coarse one's lines — and while the two origins disagreed it was
// worse than redundant, because a fine grid a fraction of a cell out of step with
// a coarse one crosses it everywhere. The origins are shared now, so the layers
// nest correctly and this can go back up; but the grid has to be unambiguously
// one clean checkerboard first.
#define LP_LAYER_COUNT                      1
#define LP_LAYER_PITCH_RATIO              2.0

// How much dimmer and thinner each successive (finer) layer is.
//
// Finer means further away, and further away means fainter and hairlier. This is
// the whole depth cue — there is no perspective here, no parallax and no
// blur-by-distance, just three scales with a consistent falloff, which turns out
// to be all the eye needs.
#define LP_LAYER_RADIANCE_FALLOFF        0.80
// A TRIM, not a doubling. Speed in pixels per second is travel over duty
// times period, and travel already carries `pitchScale` — so layer 0 is
// already twice as fast as layer 1 in px/s without anyone asking. This is
// the residual difference in SPANS per second on top of that.
#define LP_LAYER_SPEED_FALLOFF           0.85

// ─── One layer's grid ─────────────────────────────────────────────────────

// The per-layer grid is sized to the viewport at build time, so these are
// allocation bounds rather than the working size. At 16:9 layer 0 is about
// 10 x 6 cells and layer 2 about 39 x 22, whatever the resolution — the pitch
// scales with the drawable, so a 4K window gets bigger cells rather than more of
// them, and the picture is the SAME picture at every size.
//
// Ninety-six columns covers the FINEST layer at an aspect past 32:9. Beyond that
// `LatticeSpace` widens the pitch instead of overflowing, and the wires get
// sparser rather than the buffers getting unsafe.
// How many cells of grid to build OUTSIDE the visible frame, on every side.
//
// **Twelve, and the number is set by how far a runner travels.** A journey is 18
// to 79 cells on a board whose visible part is about 36 x 21, so a runner sent in
// a roughly straight line reaches the edge of the lattice and dead-ends at it —
// there is no wire beyond. Building further out moves that boundary past where
// anyone is looking. Measured: at overhang 5, 17 % of runners never reached their
// end point; at 12, 14 %; and with the avoid level lowered as well, 9 %.
//
// It is not free — the span count goes 1426 to 2700 and the illumination pass
// scales with it, 2.28 ms to 2.69 ms at 4K — and it buys lattice nobody sees. It
// is worth it only because the alternative is runners stopping in mid-air.
//
// **This is what makes the turn rule affordable.** A route ends where it leaves
// the grid, so the routes that only clip a corner of it are short whatever the
// pairing does — and a short route has too few turns to carry a runner, which
// left two thirds of the board grid-only. Building the grid past the frame moves
// that boundary out of sight: the routes that end early now end off-screen, and
// what is visible is the long interior of the network. Off-frame cells cost a bin
// test that rejects them immediately and nothing else.
#define LP_LATTICE_OVERHANG_CELLS          12

#define LP_LATTICE_COLUMNS_MAX             64
#define LP_LATTICE_ROWS_MAX                64

// ── The grid itself ──────────────────────────────────────────────────────
//
// **There is no occupancy any more: the grid is complete.** Every cell holds one
// diagonal, chosen by the parity of `column + row`, which is exactly a square
// grid turned a quarter-turn on its corner — see `LatticeTopology::cellState`
// for the derivation. Every segment is the side of a diamond and is shared with
// the neighbour on the other side of it, so a line connects one cell to the next
// and stops nowhere.
//
// What the seed varies is no longer the grid. It is which PATHS the light takes
// through it, which is `pairing`'s business.

// How far each cell side stops short of the vertex at either end, as a fraction
// of the pitch.
//
// **Zero: the sides meet, the way a checkerboard's do.** This was briefly
// non-zero to kill an X at every junction — but that X was not the grid's fault,
// it was two MISALIGNED layers, each centring its own lattice on the viewport and
// so landing a fraction of a cell out of step with the other. With one shared
// origin the junctions are real cell corners and want to be connected. The
// constant stays because a gap is a legitimate look and it costs nothing to keep
// the lever.
#define LP_SEGMENT_GAP_PITCH            0.000

// How brightly the bare grid sits when no particle is anywhere near it.
//
// The particles still draw the bright wire — that part has not changed — but the
// grid underneath them is a real, complete object rather than a set of candidates
// waiting to be lit, so it is visible as one. At zero this reverts to the
// previous behaviour, where only what a particle had recently touched existed.
#define LP_LATTICE_BASE_RADIANCE        0.220
// ── Gaps in the grid, which move ─────────────────────────────────────────
//
// A cell's side goes dark for a while and a different one lights up in its place,
// which is what the reference does — the mesh keeps its density while the holes
// in it wander. Keyed per CELL and on its own clock, separate from the runner
// routes, so a gap can open under a runner rather than only between them.
// **The share is a control, and it is a SHARE rather than a duty.** What a person
// wants to say is "a fifth of the board is missing at any moment", and the number
// the cycle actually takes is the complement of that — so the conversion happens
// once, where the uniform is built, rather than being done in the head at every
// call site. `LPKeep::weight` returns exactly zero for `1 - duty` of each cycle
// and fades within the lit part, so the fully dark share IS this number, not an
// approximation of it.
//
// The range is what the control offers. Below about a tenth the holes stop
// reading as holes and the board looks merely uneven; above about half the mesh
// stops reading as a mesh, because a lattice you can see through in every
// direction is no longer a lattice.
#define LP_GRID_GAP_PERIOD_SECONDS       19.0
#define LP_GRID_GAP_SHARE_DEFAULT        0.18
#define LP_GRID_GAP_SHARE_MINIMUM        0.10
#define LP_GRID_GAP_SHARE_MAXIMUM        0.45
#define LP_GRID_GAP_FADE_SECONDS          0.9

// How much of its region's colour the bare grid carries. Mostly none: two hundred
// faint coloured wires add up to a wash across the whole frame.
#define LP_LATTICE_BASE_SATURATION       0.45

// ─── Walking the lattice ──────────────────────────────────────────────────

// At a vertex where all four diagonals meet there are three ways to pair them
// up: both walks pass straight through, or both turn. This is the chance of the
// straight one.
//
// **It sets how many TURNS a route has, and route length follows from it rather
// than the other way round.** A route ends only where it leaves the grid, so a
// route that runs straight exits quickly and is short; one that turns often
// wanders and stays inside, so it is long AND full of corners.
//
// **Nothing counts turns any more.** There was a rule that a runner should make
// between five and twenty-five of them, and enforcing it meant deciding how far
// a runner travelled from the shape of its route — so a runner's life was a
// property of the maze rather than of the clock, and two runners on the same
// route behaved identically for no visible reason. A lifetime in seconds replaced
// it. What this constant still does is shape the network the runners travel on:
// low bias means routes that wander and stay on screen, which is what a runner
// wants under either rule.
//
// Turns per route is about `(1 - bias)` times the route's length in cells. 0.35
// gives a median of three, which is the best available without pushing routes out
// of the frame instead.
#define LP_STRAIGHT_RUN_BIAS             0.35

// There is no path-break chance any more. Its job was to end a path at a
// junction the eye can see continuing, and the degree-2 rule in
// `LatticeTopology::pairing` now does that structurally — two knobs fighting
// over mean path length is how the earlier rounds got tuned into a corner.

// A hard stop on a walk, so a closed loop cannot spin a thread forever.
//
// It is the cell count, which is a bound the geometry already guarantees: the
// pairing is a perfect matching, so every half-edge has exactly one successor
// and one predecessor and a walk is therefore a simple path or a simple cycle
// — it cannot visit an edge twice. Writing the bound down anyway is what lets
// the walk be a `for` with a compile-time limit instead of a `while (true)`,
// and setting it to a number the geometry cannot reach is what makes the
// partition EXACT rather than exact-unless-a-path-was-long.
#define LP_PATH_MAX_SPANS                4096

// The GLOBAL span capacity, packed across every layer, and the path capacity
// that follows from it — a path is at least one span, so there cannot be more
// paths than spans.
//
// **Measured.** At 16:9 the layers come to about 1400 cells; the widest case
// checked, 32:9, comes to about 1900. Six thousand is roughly three times the
// worst measurement, and `--stats` prints the real count at five drawable sizes
// so the margin stays visible rather than assumed.
//
// It is in the contract rather than in Swift alone because
// `kernel_count_runners` clears the whole route array before it is scanned, and
// "the whole route array" has to mean the same thing on both sides.
#define LP_SPAN_CAPACITY                 6144
#define LP_PATH_CAPACITY   LP_SPAN_CAPACITY

// ─── Sampling a span ──────────────────────────────────────────────────────

// A span's illumination is evaluated at points along it and interpolated
// between, rather than evaluated per pixel. One span is a few hundred pixels
// long at 4K and the pulse envelope over it is smooth, so this trades a
// per-pixel loop over the pulses for a lerp between two float4s.
//
// Spacing is in PIXELS rather than a fixed count per span, because the span
// grows with the drawable: a flat count that looked smooth at 1080p would band
// visibly at 8K. Sixteen is a quarter of the halo's standard deviation at the
// widest, which is well inside what the eye can resolve on a gradient.
#define LP_SAMPLE_SPACING_PIXELS          6.5
#define LP_SAMPLES_PER_SPAN_MAX            96

// ─── The runners ──────────────────────────────────────────────────────────

// How many runners are on the board — FOUR independent counts, one per size.
//
// **Independent, and that is the whole point of the shape.** These were shares
// of a single population, normalised so they summed to one, which meant raising
// the long runners lowered every other class's share of the board whether that
// was wanted or not. A count per class does not do that: `LP_RUNNER_COUNT_MAXIMUM`
// times four is the pool's capacity, so all four can sit at their maximum at once
// and no slider ever has to be clamped against another.
//
// The population is their SUM, and it is derived rather than set — there is no
// master control, because a master multiplier would couple the four again
// through the back door.
// Four hundred per class was the first range and it turned out to be the shape
// of the control rather than a limit of the design — the cost of a runner is one
// entry in a counting sort and one iteration of a per-route loop. Eight hundred
// each, and the pool is four times that so all four can still sit at maximum
// together.
#define LP_RUNNER_COUNT_MAXIMUM           800
#define LP_RUNNER_POPULATION_MAXIMUM     3200

// **Raised from 500 total to 700 to pay for the coverage.** Letting a runner
// land on any route, however short, is what stops parts of the board being
// permanently dark — and a runner on a route shorter than its drawn journey
// arrives early and waits out the rest of its period invisible. That is about a
// fifth of runner-time, and it showed up as a 28% drop in lit pixels. Adding two
// hundred runners buys it back; the pool has room for nine hundred more.
// **Scaled down by four when the population moved on screen.** These were 280,
// 175, 155 and 90 while spawns were spread over the whole lattice, of which only
// twenty-six per cent is inside the frame — so about a hundred and eighty runners
// were ever visible out of seven hundred. Now that both ends of a journey are
// drawn from the visible window every runner is on screen, and keeping the old
// counts would have made the board four times as dense as it has ever looked.
// The number that was tuned is what is VISIBLE, and it is unchanged.
// **Only the long class is populated by default**, so the new behaviour can be
// watched on its own. The other three are not removed and are not special: every
// class walks, backtracks and dissolves identically and differs only in its
// length range, so raising any slider fills the board immediately.
#define LP_RUNNER_COUNT_TINY_DEFAULT      500
#define LP_RUNNER_COUNT_SHORT_DEFAULT     300
#define LP_RUNNER_COUNT_MEDIUM_DEFAULT    140
#define LP_RUNNER_COUNT_LONG_DEFAULT      80

// ── A runner has a START POINT and an END POINT ──────────────────────────
//
// **It travels from one to the other and stops on arrival. There is no lifetime
// and no distance budget.** Both of those were clocks wearing a costume: a runner
// went out because a timer expired, at a place that happened to be wherever it
// had got to, which is why its disappearance never looked like an arrival.
//
// **There is no path SEARCH to do, and that is a property of the grid rather
// than a shortcut.** The drawn lattice has maximum degree two — that is what
// `LatticeTopology::pairing` enforces and what stops the wires crossing — so the
// drawn set is a disjoint union of simple paths. Between two points on the same
// route there is therefore EXACTLY ONE path, which is the arc between them, and
// between points on different routes there is none at all. A breadth-first
// search over this graph would visit the two neighbours of every vertex in turn
// and return that same arc, having done a great deal of work to discover
// something the structure already guarantees. So the runner picks a route, picks
// two points on it, and the path between them is a subtraction.
//
// The separation of the two points is drawn per runner rather than per journey,
// which is what keeps the pace harmonic: two points chosen independently would
// sometimes be adjacent and sometimes a whole route apart, and a runner crossing
// the frame in half a second next to one taking a minute is the chaos this spent
// several rounds removing. The route is then chosen to be long enough to hold
// the journey — see `LP_RUNNER_SEED_ATTEMPTS`.
//
// **Five to twenty cells, and the ceiling is set by the BOARD.** The two points
// are at least five cells apart so a runner always makes a real crossing rather
// than a twitch, and at most twenty because the grid is about 46 x 31 cells: a
// runner asked to travel forty in a roughly straight line runs off the edge and
// dead-ends there.
//
// Measured at 18-79 cells, 61 % of runners never reached their end point — the
// median walk got 27 cells of an intended 40, and some managed one. That is not
// the gaps closing in front of them, it is the board running out. At 5-20 the
// journey fits the board and the light actually arrives.
//
// The two small classes get the longer journeys: they are meant to be a constant
// presence that simply keeps moving, while the long ones sweep through and are
// gone.
// **The two points are FAR apart, and the minimum is the number that matters.**
// Six spans was the old floor and it produced runners that appeared, crossed
// half a dozen cells and were gone — technically a journey, visually a flicker.
// Eighteen spans is most of the way across a 1080p frame at the default cell
// density, and the small classes go to eighty.
// How much longer than the straight line a journey is allowed to take.
//
// The destination is placed a certain number of cells away, but the path to it
// is not a straight line: steering round closed cells lengthens it, and the
// lattice only offers diagonal moves. A runner whose clock is set by the
// straight-line distance runs out before arriving. Measured share of runners
// reaching their destination: 72 % at 1.0, 90 % at 1.6, 92 % at 2.2, 95 % at 3.0.
//
// 1.6 rather than 3.0 because the slack is time spent ARRIVED — the dash has
// already retracted and the runner is invisible until its period ends — so the
// last five points cost about sixty per cent of the pool's visible time against
// twenty-five. The population control is the better way to buy brightness.
// The least a destination may be from where the runner started, in cells.
//
// **A guarantee, not a hope.** Every previous model let a runner end up going
// nowhere: first by stopping when it found no open wire, then — after that was
// fixed — by having its destination CLAMPED to the edge of the lattice, which
// silently turned a seventy-cell journey into a one-cell one for anything seeded
// near a border. Reflecting the overshoot inward fixed that but answered the
// wrong question — a runner near an edge bounced back to land beside its own
// start, so journeys never crossed the board. The bearing's ray is now cast to
// the edge and the journey takes as much of it as there is, turning round when
// the other way has more room.
#define LP_RUNNER_JOURNEY_MIN_CELLS          8

// How far a journey goes is not fixed: the destination is any cell on the board
// outside a hole around the start, so the distance is whatever the draw gives.
// See `LPJourney::destination`.
//
// The excluded block's radius, as a share of the board's longer side rather than
// a count of cells, so it means the same thing on a phone as at 4K. A fifth was
// tried and was not enough — eleven cells on a board of fifty-five still reads as
// "near where it started" — and a third was still close, so it is two fifths.
// Every cell within that many steps in x and y is removed from the draw entirely.
//
// This is close to the practical ceiling. The block is a square of side
// 2 x share x longer, so at two fifths it already covers more of a board than it
// leaves: what remains is a border ring, and the lattice overhangs the viewport
// by LP_LATTICE_OVERHANG_CELLS on every side, so pushing further sends most
// destinations off screen.
//
// There is no retry count any more. The selection counts the cells outside the
// block and picks among exactly those, so a near destination is not improbable,
// it is impossible.
#define LP_RUNNER_START_EXCLUSION_SHARE   0.40

// ── Keeping the journey where it can be seen ─────────────────────────────
// The lattice is built well past the frame, so at 1920 x 1080 it is 60 x 45 cells
// of which 35 x 20 are on screen — twenty-six per cent. Drawing spawns and
// destinations over the whole lattice therefore put three journeys in four out in
// the margin, which is the real reason runners did not read as travelling: they
// were travelling, off screen.
//
// So both ends are drawn from the VISIBLE window instead, widened by this margin
// so a runner can still enter and leave the frame rather than every journey
// starting and stopping inside it. The overhang stays exactly as it was — it is
// what keeps short routes ending out of sight — and nothing about the grid
// changes; only where the population is placed on it.
#define LP_RUNNER_VISIBLE_MARGIN_CELLS       3
// ── Finding the way there ────────────────────────────────────────────────
// The search is a depth-first one over the lattice, ordered best-first, with the
// path it has built so far serving as its own visited set. `BUDGET` bounds the
// node expansions so a runner in a badly closed region cannot cost an unbounded
// frame; when it runs out the runner walks the deepest path the search reached,
// which is a real path towards the target and not a stub.
//
// It is a SEARCH and not the greedy steering it replaces, because greedy has no
// way back: it walks into a pocket and the only recovery is to reverse, which on
// screen is a runner changing its mind. Backtracking happens inside the search,
// before anything is drawn, so what is drawn is a path that reaches the end.
//
// **Ninety-six is where the measurement put it, and the curve is steep.** The
// budget bounds the WORST runner in a SIMD group, and a group runs until its
// slowest member stops — so the tail sets the frame time for everyone in it:
//
//     budget  96 -> 2.78 ms, 97 % of runners reach their destination
//     budget 160 -> 5.03 ms, 98 %
//     budget 256 -> 5.49 ms, 98 %
//
// The last point of arrival costs 2.3 ms, which is more than the entire rest of
// the frame. At 96 the search is free against the greedy walk it replaced.
#define LP_RUNNER_SEARCH_BUDGET             96

#define LP_RUNNER_PATH_SLACK               1.60

// How much travel a runner's LIFETIME pays for, in spans. Not the distance to
// its destination — that is half the board, see `LPJourney::destination` — but
// the budget the generation clock allows, which must comfortably exceed it or
// the runner dissolves before it arrives. Half the longer side is about 23 cells
// at 4K and 27 on a small window, so the floor is set above both.
#define LP_RUNNER_JOURNEY_SPANS_MIN        34.0
#define LP_RUNNER_JOURNEY_SPANS_MAX        60.0
#define LP_RUNNER_SMALL_JOURNEY_SPANS_MIN  45.0
#define LP_RUNNER_SMALL_JOURNEY_SPANS_MAX  90.0

// ── Walking round a closed cell ──────────────────────────────────────────
//
// **A runner re-plans at every junction, and this is what that costs.**
//
// The drawn lattice has maximum degree two, so a route is a simple path and
// there is exactly one way along it — which is why nothing here ever searched
// for a path. But a gap can close a cell IN FRONT of a moving runner, and on a
// degree-two graph that disconnects the route: there is no way round, not a hard
// one, none at all.
//
// The way round exists one level up. Every VERTEX of the candidate lattice has
// four wires meeting at it, and the pairing picks two; the other two are real
// wires belonging to other routes. So a detour is not a search through invisible
// geometry — it is taking the other pair at a junction and continuing on
// whichever route that lands on.
//
// **The walk is replayed from the journey's start on every frame, and that is
// what keeps it a closed form.** The gap pattern is a pure function of the clock,
// so every decision the runner makes is too — which means the whole path can be
// recomputed from `(identity, generation, time)` with nothing stored between
// frames. Storing the path instead would have been cheaper per frame and would
// have ended the picture being reproducible from the clock alone, which every
// measurement in this project rests on.
//
// A journey is six to seventy spans, so the replay is at most this many steps.
#define LP_RUNNER_WALK_STEPS_MAX           96

// How lit a cell has to be for a runner to walk into it.
//
// A level rather than zero. A cell whose gap is fading in will be dark by the
// time a runner is halfway across it, so committing on the strength of it being
// technically still lit just moves the artefact a second later.
#define LP_RUNNER_GAP_AVOID_LEVEL         0.35

// How many CELLS of one runner's dash can be drawn.
//
// **Twenty, because a runner is now measured in pixels.** The long class tops
// out at `LP_RUNNER_LENGTH_LONG_MAX` = 1000 px, and at 1080p a cell pitch is
// about 55 px — so a long runner spans roughly eighteen cells, plus the partial
// one at each end. At twelve its tail would simply not be drawn past the twelfth
// cell, and because the dropped set shifts as the runner advances the tail would
// POP cell by cell as it moved. The slots are cheap: the sort scans a runner's
// ACTUAL count, not the capacity, so unused slots cost nothing per frame.
//
// The original note, which is the reason the number is not six:
// The walk emits one segment per cell, so what this bounds is the dash's length
// in cells: `LP_RUNNER_LONG_MAX` is ten spans, which touches up to twelve cells
// once the partial one at each end is counted. At six, a long runner's tail was
// simply not drawn past the sixth cell — and since the dropped set shifts as the
// runner advances, the tail POPPED cell by cell as it moved. That is not the
// faint end of the dash either: the body only ramps down over the last 22 %, so
// six of twelve cells meant losing brightly lit ones.
//
// It was six because the number was reasoned about as "one plus the detours
// inside a dash", which is the count of ROUTES a dash spans. That is a different
// question from the count of cells, and only the second one bounds the drawing.
#define LP_RUNNER_TRAIL_SEGMENTS            20

// The least time a runner may take to shrink into its end point.
//
// **The dissolve was tied to the dash's own length, and for the small classes
// that is a blink.** The tail retracts at the runner's speed, so the shrink lasts
// `dashLength / speed` — which for an extra-short dash of 0.02 to 0.10 spans at
// three spans a second is seven to thirty-three MILLISECONDS. One to four frames.
// The long class got three seconds and looked right, which is why this survived
// being looked at.
//
// So the retraction is given its own duration and the tail moves at whatever rate
// that implies rather than at the runner's speed. It is eased at both ends —
// smootherstep, whose second derivative also vanishes — so the dash stops growing
// and starts retracting without a corner in between.
#define LP_RUNNER_SHRINK_SECONDS_MIN      1.10

// ── The dash grows out of its start point and shrinks into its end ───────
//
// **This is what the blink was, and no amount of fading fixed it.** A runner used
// to appear at full length with its brightness ramped up from zero, and vanish
// the same way — so what the eye saw was a dash-shaped object materialising in
// mid-air and then dissolving in mid-air. Slowing the fade to fourteen seconds
// made it a slow blink. The fade was the wrong mechanism entirely.
//
// What the reference does is geometric. A runner's head sets off from the start
// point with the tail still ON it, so the dash GROWS from nothing to its full
// length as the head pulls away. At the far end the head stops at the end point
// and the tail keeps coming, so the dash SHRINKS into the end point and is gone.
// Nothing ever changes opacity; there is no `lifeFade` any more. A runner appears
// and disappears the way a train enters and leaves a tunnel, and the moment of
// creation is invisible because at that moment it has no size.
//
// So the journey is MONOTONE: start to end, no doubling back. The advance and
// retreat cycle went with it — a head that reverses has no consistent tail, and
// "which end is the front" stops having an answer. The dwells stayed, because a
// runner that pauses on its way still has a well-defined front.
// **A runner never stops between its two points.** There was a move-and-dwell
// cycle here — travel for a few seconds, pause for up to a second and a half,
// travel again — added when the brief was "stop at some point and return
// backward". It is what a runner appearing, sticking, and then setting off again
// actually was. A pause in the middle of a journey reads as a stutter rather than
// as a rest, because nothing on screen explains why the light stopped.
//
// So the travel is constant velocity from start to end, and the only two moments
// a runner is not moving are the ones that are supposed to look that way: the
// head waiting at the end point while the tail catches up, and the interval after
// it has arrived, which is at zero length and invisible.

// How fast a runner travels, in span lengths per second — a span being one cell
// diagonal, so this is resolution-independent by construction.
//
// The spread is a fifth of the mean, which is what makes the motion read as
// harmonic: neighbours travel together rather than each at its own arbitrary
// rate. The variety comes from the fast minority below.
//
// Keyed on the runner's IDENTITY rather than on its life, because a life is now
// a distance and its duration is that distance over this speed — a speed that
// re-rolled per life would make the life's length depend on a draw that the
// life's own index selects.
#define LP_RUNNER_SPEED_SPANS_MEAN        3.0
#define LP_RUNNER_SPEED_SPANS_SPREAD      0.6

// The shortest route a runner will be seeded on, in spans.
//
// There is no floor on a route's length and no search for one. Both were tried
// and both left part of the board permanently dark — see the long note in
// `kernel_place_runners`, which is where the three attempts at this rule are
// written down. The route is one span-uniform draw per journey.

// ── The flare when a head crosses a junction ─────────────────────────────
//
// **A behaviour the reference has and this did not.** Successive frames show a
// brief white overexposed spot at a corner — brightest at the instant a head is
// on it, gone a few frames later — which reads as the light turning rather than
// as a permanently bright junction. The corner flares were previously a constant
// weight on whatever radiance happened to be there.
//
// The burst is a Gaussian in how far the head has travelled PAST the junction,
// not in time, which is what keeps it closed-form: as the head moves on, the
// flare decays on its own, and a slow runner's flare lasts proportionally longer
// — which is also what the reference does.
#define LP_CORNER_FLARE_BOOST             5.0
#define LP_CORNER_FLARE_SIGMA_SPANS      0.18

// What share of runners are the fast ones, and how much faster they are.
//
// One per cent. The rest travel together at nearly the same rate — see the speed
// spread above — so a fast one reads as an event against a calm field rather
// than as one more thing moving at its own arbitrary speed. Drawn once per LIFE,
// so a runner that is fast stays fast until it respawns.
#define LP_RUNNER_FAST_SHARE              1.0
#define LP_RUNNER_FAST_SPEEDUP            3.2

// There is no per-route bin capacity, and the reason it went is worth keeping.
//
// The first version gave every route a fixed sixty-four slots, which is four
// times the mean at a thousand runners over sixty-five routes. It overflowed
// immediately, and not marginally — a hundred and seventeen runners dropped.
// The mean was never the right statistic: runners are drawn uniformly over SPANS
// so that the board fills evenly, and route lengths run from one span to a
// hundred and sixty-five, so the longest route legitimately holds a fifth of the
// entire pool. Any fixed capacity is therefore either wasteful by two orders of
// magnitude or wrong.
//
// A counting sort has no capacity to get wrong. Count per route, prefix-sum the
// counts into offsets, then write each route's members at its offset — three
// dispatches, no atomics, output in runner-index order and so identical run to
// run. The whole index array is `LP_RUNNER_POPULATION_MAXIMUM` words, which is
// four kilobytes, against the twenty-four megabytes a per-route capacity that
// could not overflow would have cost.

// ── How long a runner is, in cells ───────────────────────────────────────
//
// FOUR sizes with a MIN and MAX each, and a share of the population each. Four
// discrete sizes rather than one mean with a spread, because a spread clusters
// everything at the mean and makes the long ones as common as the short ones; a
// min and a max within each size, because two runners of the same class should
// not be the same length.
//
// **The shares below are DEFAULTS.** Each is a control now, and what reaches the
// shader is three cumulative thresholds normalised to one — see
// `LPIlluminationUniforms.sizeThreshold*`. So the sliders are relative weights
// and the panel shows each one's normalised percentage, which is the number that
// is actually true of the board.
//
// **Size is drawn per LIFE, not per runner index.** It used to be fixed for the
// life of the app because the size decided the lifetime and the lifetime decided
// the generation, which is circular. Now that the lifetime is drawn on its own,
// the size is free to be re-rolled every time a runner respawns — so the same
// pool cycles through all four classes rather than each slot being permanently
// one of them, and the requested split holds at every instant across the whole
// board instead of only in the long-run average.

// ── The extra-short class, and it is measured ────────────────────────────
//
// **The reference is dominated by marks far shorter than anything here was.**
// Connected components of the lit pixels in a native 3840 x 2160 frame, at
// thresholds of 110, 140 and 165 alike, give a dash length distribution whose
// MEDIAN is 20 px and whose lower quartile is 10 px. A span is 561 px at that
// resolution, so the median mark on the reference board is 0.04 of a span and a
// quarter of them are under 0.02 — while the smallest class here started at 0.35.
// The whole bottom of the distribution was missing.
//
// **The floor is set by the SAMPLING, and this is where the blinking came from.**
// Illumination is evaluated at points along a span and interpolated between them
// — `LP_SAMPLE_SPACING_PIXELS` apart, which works out at about a tenth of a span
// however large the drawable is. A dash shorter than that gap falls BETWEEN two
// sample points for most of its travel and lands on one occasionally, so it
// flashes for a single frame at a time.
//
// It was 0.02 to 0.10 spans, which at 1080p is 1.6 to 7.8 PIXELS against a
// sampling interval of 8.7. Measured with only that class on the board: 4751
// one-frame spikes in 48 frames, against exactly ZERO for short, medium and long.
// Raising it to 0.16 puts the shortest dash comfortably above the interval and
// the count goes to zero.
//
// **The measurement that produced 0.02 was misread rather than wrong.** The
// reference's marks were sized by thresholded connected components, and a
// component includes the wire's GLOW, not just the lit body — so a median
// component of 20 px is a considerably shorter dash wearing a halo. What the
// numbers said was the size of the mark on screen; what they were taken for was
// the length of the dash.
//
// It is still deliberately below the "reads as a dash" floor of the other three:
// the head Gaussian is about as wide as the body, so an extra-short runner reads
// as a bright TICK rather than as a dash with two ends.
// ── How long a runner is, in PIXELS ──────────────────────────────────────
// The moving light is a polyline of this length, running back from the head
// along the path the runner walked and crossing cells wherever the path does.
//
// **Pixels rather than spans, which is a deliberate change of meaning.** In
// spans a runner was a fixed number of CELLS long, so it grew and shrank with
// the grid; in pixels it is a fixed length on screen, so a thousand-pixel runner
// is the same streak at 1080p and at 4K and simply covers fewer cells at the
// higher resolution. Ten to a thousand across the four classes, continuous, so
// raising a class's slider produces runners that sit next to the neighbouring
// class rather than in a gap.
//
// Two consequences worth knowing before changing these:
//
//   * The upper end is bounded by `LP_RUNNER_TRAIL_SEGMENTS`, which caps the
//     dash in CELLS. A thousand pixels is about eighteen cells at 1080p.
//   * The lower end is bounded by `LP_SAMPLE_SPACING_PIXELS`. Illumination is
//     sampled every eight pixels, so a dash shorter than about six intervals —
//     48 px — cannot be resolved and is faded in proportion by `dissolveFade`
//     rather than being allowed to flicker. A 10 px runner therefore draws at
//     roughly a fifth brightness. That is the fade doing its job, not a bug;
//     making it bright would mean sampling ~1.7 px apart, which multiplies the
//     frame's largest dispatch by nearly five.
#define LP_RUNNER_LENGTH_TINY_MIN         10.0
#define LP_RUNNER_LENGTH_TINY_MAX         80.0
#define LP_RUNNER_LENGTH_SHORT_MIN        80.0
#define LP_RUNNER_LENGTH_SHORT_MAX       250.0
#define LP_RUNNER_LENGTH_MEDIUM_MIN      250.0
#define LP_RUNNER_LENGTH_MEDIUM_MAX      500.0
#define LP_RUNNER_LENGTH_LONG_MIN        500.0
#define LP_RUNNER_LENGTH_LONG_MAX       1000.0

// Size no longer sets a lifetime or a duty. Every runner draws its life from
// `LP_RUNNER_LIFETIME_MINIMUM`..`MAXIMUM` and travels for the whole of it —
// there is no dark interval to be dutied, because a runner that is not travelling
// is simply one that has not been born yet or has already died. The size class
// now decides one thing only, which is how long the dash is.

// ── The shape of one pulse: a particle, and the wire it draws ────────────
//
// **The particle DRAWS the wire. There is no permanent mesh underneath.** What
// reads as one in the reference is the trail of everything that has recently
// passed — which is exactly why the arrangement turns over: a 1200 x 1200 native
// crop holds its wire coverage constant at 8.3% while the overlap with the
// t = 2 s frame falls to 0.86 by eight seconds and 0.60 by fifty.
//
// So brightness at a point is a compact Gaussian HEAD — the particle, whose width
// is a fraction of one span and does not grow with anything — plus a TRAIL that
// is simply how long ago the head went past, decaying with the time constant
// below. Both come out of one closed form; see `LPRunner::brightness`.
#define LP_RUNNER_HEAD_SIGMA_SPANS       0.065

// How bright the dash's body is relative to the bright point at its leading end,
// and how much of the dash each end ramp takes.
//
// The softness is a fraction of the dash, so a long runner gets a proportionally
// longer ramp and a short one stays crisp — which is what keeps a half-cell dash
// reading as a dash rather than as a smudge.
#define LP_TRAIL_LEVEL                   0.62
#define LP_RUNNER_END_SOFTNESS           0.22

// There is no previous generation to evaluate. A runner is a bounded dash with
// no tail behind it and its life fades out before the next one begins, so the
// generation before this one contributes exactly nothing — which is one loop
// gone from the innermost part of the illumination pass.

// Per-pulse peak radiance, before the palette. The spread is wide on purpose:
// the reference has chains that barely lift off the background next to chains
// that clip to white, and a narrow spread makes every pulse read as the same
// pulse in a different place.
#define LP_RUNNER_RADIANCE_MEAN           2.40
#define LP_RUNNER_RADIANCE_SPREAD          1.60

// ─── The wire ─────────────────────────────────────────────────────────────
// All widths are fractions of the cell pitch, never pixels, so the picture
// scales with the drawable instead of turning into hairlines at 8K.

// The profile is a tight core plus a much wider, much fainter halo:
//
//     profile(d) = exp(-d^2 / 2 sigma_core^2) + w exp(-d^2 / 2 sigma_halo^2)
//
// **One Gaussian will not do it, and the reason is visible in a single frame.**
// A crushed-black crop of the reference shows a one-pixel core sitting inside a
// glow tens of pixels across. Fitting one Gaussian to that gives either a core
// too soft to read as a wire or a halo too tight to bloom, and no amount of
// tuning the single sigma finds a value that is both.
//
// **The wire is a HAIRLINE, and these numbers are measured off the 4K master.**
// A 4x zoom on a single unlit wire there is about two pixels across at native
// resolution, against a cell pitch of 397 — so the core sigma is 1/400th of the
// pitch, not the 1/36th the first version of this file used. That one number is
// most of why the earlier build read as thick coloured ribbons where the
// reference reads as drawn lines: the wires were eleven times too wide relative
// to the cell they sit in.
#define LP_CORE_SIGMA_PITCH            0.0032
#define LP_HALO_SIGMA_PITCH            0.0180
#define LP_HALO_WEIGHT                  0.110

// How far out the profile is carried before it is treated as zero, in halo
// standard deviations. This sets the binning radius, so it is paid for in bin
// occupancy: at 3.2 the halo is down to 0.6% of its peak, which is below the
// dither step and therefore genuinely invisible.
#define LP_SUPPORT_SIGMAS                 3.2

// ── Which wires are drawn at all, and for how long ───────────────────────
//
// The candidate lattice is fixed and every wire in it sits at the same place
// forever — twenty-second slit-scans of the reference are perfectly flat. What
// changes is WHICH of them are drawn: coverage is constant while the overlap with
// an earlier frame decays. So each edge gets its own slow visibility cycle, keyed
// on its cell so neighbours turn over independently, crossfaded in and out over
// about a second so nothing pops.
//
// The period is the timescale the overlap table gives: half the decay towards the
// floor has happened by sixteen seconds.
#define LP_KEEP_PERIOD_SECONDS           26.0
// What fraction of its cycle an edge is drawn for. Together with the fade this
// sets the coverage, which the reference holds at 8.3% of a crop.
#define LP_KEEP_DUTY             1.00
#define LP_KEEP_FADE_SECONDS              1.2
// Each finer layer turns over more slowly — "the first layer move a lot, the next
// layer less".
#define LP_KEEP_PERIOD_FALLOFF           1.70

// ─── Corners and sparkles ─────────────────────────────────────────────────

// The extra radial flare where a path turns. Radius is in cell pitches; weight
// is relative to the wire's own peak.
//
// Corners get their own primitive rather than falling out of two overlapping
// wires, because two Gaussians crossing at 90 degrees sum to about 1.4x their
// peak and the reference's corners are plainly brighter than that.
#define LP_CORNER_SIGMA_PITCH           0.014
#define LP_CORNER_WEIGHT                0.140

// The fine bright speckle along a lit wire. Frequency is in cycles per cell
// pitch of arc length, so it scales with the picture; sharpness is the exponent
// that turns a smooth wave into isolated points.
//
// It is folded into the illumination sample rather than drawn as sprites, which
// is what makes it read as being ON the wire — and it goes through the bloom
// prefilter for free, which is most of why it reads as bright at all.
#define LP_SPARKLE_FREQUENCY             37.0
#define LP_SPARKLE_SHARPNESS             24.0
#define LP_SPARKLE_STRENGTH              0.50

// ─── Chromatic aberration ─────────────────────────────────────────────────

// Lateral aberration, as a fractional change in the DISTANCE to the wire per
// unit of normalised radius from frame centre.
//
// **It is applied to the geometry, not to the composited image.** Offsetting
// three channel samples in texture space does nothing at the centre of the
// frame, and away from it a linear sampler reading a one-pixel wire at three
// slightly different points does not fringe the wire, it dims and shifts it —
// energy is not conserved and the ghost maze goes grey. Magnifying the wire per
// channel is what lateral aberration physically IS, and it fringes correctly at
// every radius including zero.
//
// The profile is evaluated once and expanded to first order for the other two
// channels — see `LPNeon::profileDerivative`, which agrees with a
// finite difference precisely because a wrong derivative here is invisible in
// review.
#define LP_ABERRATION_STRENGTH          0.012

// A small texture-space aberration on the BLOOM chain only, in texels. On a
// heavily blurred texture there is no fine detail to lose, and this is the part
// of the effect that actually reads as a lens rather than as a wire.
// ── The defocused bands at the top and bottom ────────────────────────────
//
// A depth-of-field cheat: the board reads as a plane tilted away from the
// camera if its far edges lose focus, and it costs nothing like a real one.
//
// `BAND` is the fraction of the frame's HEIGHT each band covers, top and
// bottom. The blur itself is not a radius: the composite crossfades the sharp
// scene into two progressively downsampled copies of it, so the strength is set
// by WHICH copy is being read rather than by how far the taps reach. That is
// also resolution-independent for free, since the copies are fractions of the
// drawable rather than counts of texels.
//
// **The first attempt was a radius, and it was wrong.** Sampling the
// full-resolution scene on a twelve-tap disc gave twelve visible copies of every
// wire instead of a blur — sparse taps on detail a pixel and a half wide produce
// replicas, and jittering the ring angles only rearranges them. Halving the
// resolution first removes the frequencies that alias; a bilinear read of the
// result is smooth by construction.
//
// The ramp across the band is a smoothstep. A linear one puts a visible line
// where the band starts, because the eye finds the discontinuity in the first
// derivative of sharpness.
#define LP_EDGE_BLUR_BAND                0.22

#define LP_ABERRATION_BLOOM_TEXELS        1.4


// ─── The palette ──────────────────────────────────────────────────────────

// Hue is an ANGLE IN DEGREES everywhere in this project. Nothing stores a
// palette coordinate in [0,1]; the wraparound is the whole difficulty and
// degrees keep it in view.

// How far a pulse's hue travels over its own length.
//
// **Measured off a single segment.** A crushed-black crop of the reference shows
// one span running magenta -> red -> orange -> yellow -> white -> green -> teal
// as a pulse crosses it. That is 310 degrees through 360 and on to 175, so the
// sweep is 225 degrees, and it is what makes the picture read as rainbow rather
// than as coloured lines.
//
// Only the SPAN of that is a constant of the palette. Where it began — magenta,
// at 310 — is a fact about the region that particular span crossed, not about
// pulses in general, and adding it as an offset was the first version's mistake:
// it rotated every hue in the frame two thirds of the way round and turned a
// picture of oranges and greens into a picture of magentas. The sweep starts
// wherever `regionHueDegrees` says, and `LP_HUE_START` survives only as the
// anchor the sweep is measured against.
#define LP_HUE_SWEEP                     70.0

// Where in that sweep the region's own hue falls, as a fraction from the head.
//
// **Without this the region field does not do what it says.** A sweep that
// STARTS at the region hue and runs forwards puts the average hue half a sweep
// past it, so a field of yellows and oranges renders a frame of greens and
// cyans — which is precisely what the first tuned build looked like next to the
// reference. Placing the region a third of the way in centres the visible colour
// on the field rather than on its successor.
//
// A third rather than a half because the measured sequence is not symmetric: it
// runs magenta, red, orange, yellow, green, teal, so the head sits below the
// region and rather less far below it than the tail sits above.
#define LP_HUE_SWEEP_LEAD                0.50

// How much a pulse's own starting hue is jittered, in degrees, so two pulses in
// the same region are not the same colour.
#define LP_RUNNER_HUE_JITTER              55.0

// The slow spatial hue field, as four corner hues in degrees.
//
// These come from the reference's TEMPORAL AVERAGE, which stays strongly
// coloured per region — upper-left yellow-green, upper-right red, lower-left
// orange, lower-right green-cyan. A full hue cycle over time would average to
// grey, so the regional colour cannot be coming from the sweep above; it is a
// separate field that sets where each pulse's sweep BEGINS.
//
// They are blended as unit vectors and read back with `atan2`, never lerped as
// angles — halfway between 350 and 20 is 5, and a naive lerp says 185, which is
// the opposite colour.
#define LP_REGION_HUE_TOP_LEFT           55.0
#define LP_REGION_HUE_TOP_RIGHT           5.0
#define LP_REGION_HUE_BOTTOM_LEFT        30.0
#define LP_REGION_HUE_BOTTOM_RIGHT       95.0

// How many texels the baked hue ramp has. One dimension, hue 0-360.
#define LP_PALETTE_SIZE                   256

// ─── The background ───────────────────────────────────────────────────────

// The four corners, as sRGB hex exactly as they were measured off a heavily
// blurred frame of the reference.
//
// Kept as hex rather than twelve separate floats because that is the form the
// measurement was taken in and the form anyone checking it will paste into a
// colour picker. Both languages decode them the same way, and the
// compares the decode and the sRGB-to-linear conversion, because a colour-space
// slip here is undetectable by reading the code and obvious on screen.
#define LP_BACKGROUND_TOP_LEFT       0x20312E
#define LP_BACKGROUND_TOP_RIGHT      0x170F26
#define LP_BACKGROUND_BOTTOM_LEFT    0x160C1F
#define LP_BACKGROUND_BOTTOM_RIGHT   0x274351

// ─── The composite ────────────────────────────────────────────────────────

#define LP_EXPOSURE                       1.0
#define LP_SATURATION                    1.12

// Five levels, summed in the fragment shader with fixed weights, and NO
// upsample pass. A progressive upsample reconstructs detail that this picture's
// bloom does not have — every source of glow in it is already a smooth halo —
// and it would cost a second texture chain to do it.
#define LP_BLOOM_LEVELS                     5
#define LP_BLOOM_INTENSITY               0.70
// The knee sits above the background's own luminance so the corner gradient
// never blooms. A blooming background is what turns a dark picture grey.
#define LP_BLOOM_KNEE                    0.28

#define LP_VIGNETTE_STRENGTH             0.20
#define LP_VIGNETTE_START                0.35

#define LP_GRAIN_STRENGTH               0.016
#define LP_DITHER_STEPS                 255.0

// The clock is reduced modulo this many seconds so a `float` keeps its
// resolution indefinitely. Nothing here loops, so the only requirement is that
// it is large enough for the wrap to be rare and small enough that the float
// still has sub-millisecond precision at the top of the range.
#define LP_CLOCK_WRAP                  4096.0

// ─── Tiles ────────────────────────────────────────────────────────────────

// A tile is 32 x 32 pixels and a threadgroup is 32 x 8, so FOUR groups cover one
// tile and each of them reads exactly one bin list. The group is not 32 x 32:
// a kernel with several `exp` calls and a threadgroup array reports a
// `maxTotalThreadsPerThreadgroup` below 1024 from register pressure alone, and
// `RasterPass.init` would then refuse to build the app on the hardware it is
// meant for.
#define LP_TILE_WIDTH                      32
#define LP_RASTER_THREADGROUP_HEIGHT        8

// How many spans and corners one tile's bin can hold.
//
// **Measured rather than chosen.** Because the pitch scales with the drawable,
// a span's capsule covers about the same number of tiles at every resolution:
// roughly 35, against ~8000 tiles at 4K and ~240 spans, which is an average
// occupancy near 1.1. The peak is at a vertex where four wires and a corner
// flare overlap. The worst tile was measured at 1080p, 4K, 6K and at
// extreme aspect ratios; if it ever approaches these numbers they are wrong.
#define LP_SPAN_BIN_CAPACITY               32
#define LP_CORNER_BIN_CAPACITY             24

// ─── Buffer slots ─────────────────────────────────────────────────────────

typedef enum {
    /// One `LPCellState` per cell, one word each.
    ///
    /// Two bits would fit sixteen to a word and save twelve of the sixteen
    /// kilobytes this costs. It is not worth it: packing would put four threads
    /// on one word in the seeding kernel, which means either a read-modify-write
    /// race or a kernel restructured around words instead of cells, and every
    /// reader would unpack. Sixteen kilobytes is less than this comment's share
    /// of the binary.
    LPBufferCellStates       = 0,
    /// One directed half-edge index per directed half-edge: what to walk next.
    /// `LP_HALF_EDGE_NONE` ends a path.
    LPBufferHalfEdgeNext     = 1,
    /// Per directed half-edge: whether the vertex it arrives at SELECTED it. An
    /// edge is drawn only if both of its half-edges are kept — see the note in
    /// `kernel_pair_vertices`.
    LPBufferHalfEdgeKept     = 19,
    /// One per cell, on its even half-edge: does this cell hold a wire at all.
    /// Scanned into a cell-to-span map, which is what makes a span index
    /// independent of the pairing.
    LPBufferCellOccupied     = 20,
    /// Per directed half-edge: whether it starts a path, and how long that path
    /// is. Written by `kernel_mark_path_starts`, scanned into the two tables
    /// below.
    LPBufferPathStartFlags   = 2,
    LPBufferPathStartLengths = 3,
    /// The two exclusive prefix sums: which path index a start becomes, and
    /// where that path's spans begin. Both are what make the build DETERMINISTIC
    /// — an atomic counter would hand out indices in whatever order the threads
    /// happened to finish, and the pulse-to-path mapping is a function of the
    /// path index.
    LPBufferPathStartScan    = 4,
    LPBufferPathSpanScan     = 5,
    /// Per path: its arc length in pixels.
    LPBufferPathLengths      = 6,
    /// One `LPRunnerJourney` per runner: its start, its end, its length and how
    /// far along it is. Written every frame by `kernel_walk_runners` and read by
    /// nothing in the render path — it exists so a runner's journey is a thing
    /// that can be inspected and asserted about rather than only inferred from
    /// the picture. Sized at `LP_RUNNER_POPULATION_MAXIMUM`.
    LPBufferRunnerJourneys   = 21,
    /// The counting sort of the pool by route. `runnerIndices` holds every live
    /// runner exactly once, grouped by route and ascending within a group;
    /// route `p` owns `[offsets[p], offsets[p] + counts[p])`.
    ///
    /// Three buffers rather than one array of fixed-size bins, because route
    /// lengths differ by two orders of magnitude and so therefore do the group
    /// sizes — see the note where `LP_RUNNER_BIN_CAPACITY` used to be.
    /// `LP_RUNNER_POPULATION_MAXIMUM` x `LP_RUNNER_TRAIL_SEGMENTS` of
    /// `LPRunnerSegment`, at a fixed stride so a runner's slots are its own and
    /// nothing has to be allocated. Unused slots carry `LP_RUNNER_NO_PATH`.
    LPBufferRunnerSegments   = 25,
    /// Just the ROUTE of each segment, in its own tightly packed array.
    ///
    /// **Structure of arrays, and it is worth a third of the frame.** The two
    /// sort passes scan every segment slot to test one field, and reading it out
    /// of the 40-byte record meant a cache line fetched per four-byte answer.
    /// Measured: splitting the field out took 4K from 3.46 ms to 2.51 ms with
    /// the picture byte-for-byte identical.
    ///
    /// **Binning by SPAN instead of by route was tried here and reverted.** A
    /// segment is one cell of one runner's dash, so a span's own bin should hold
    /// a handful where a route's holds every segment along it — it looked like a
    /// strictly smaller inner loop for the same answer. It was worth 2% and it
    /// changed a fifth of the pixels by up to 167 levels, which is far too much
    /// to be the boundary rounding the idea predicts. Not shipping a change whose
    /// effect is not understood is the whole of the reason; the note is here so
    /// the next person does not spend the afternoon rediscovering it.
    LPBufferSegmentRoutes    = 26,
    /// One count per runner: how many of its `LP_RUNNER_TRAIL_SEGMENTS` slots it
    /// actually filled.
    ///
    /// **The scans iterate this, not the capacity.** A dash covers one to three
    /// cells most of the time and twelve only at the longest, so a flat loop over
    /// every slot spent nine tenths of itself reading empties. Raising the slot
    /// count from six to twelve — which the long class needs, see
    /// `LP_RUNNER_TRAIL_SEGMENTS` — doubled that waste and cost 0.9 ms; skipping
    /// the empties gives it back and then some.
    LPBufferSegmentCounts    = 27,
    /// The counting sort of the SEGMENTS by route — indices into the buffer
    /// above, not runner indices.
    ///
    /// **Sorting the RECORDS instead of the indices was tried and reverted.** The
    /// reasoning was that `segments[binIndex[k]]` is a gather, and every sample
    /// point on a route walks its whole bin — nine million scattered 40-byte
    /// reads a frame. Copying the records into bin order to make that walk
    /// sequential measured 2.84 ms against 2.49 ms: SLOWER, byte-identical.
    ///
    /// The premise was wrong. Only about fourteen hundred segments are live at
    /// once, which is fifty-six kilobytes — the whole working set fits in cache,
    /// so the gather was already nearly free and the copy was pure added work.
    /// A gather is only expensive when the thing gathered from is large.
    LPBufferRunnerIndices    = 22,
    LPBufferRunnerBinCounts  = 23,
    LPBufferRunnerBinOffsets = 24,
    /// Per span, `float4(startX, startY, endX, endY)` in viewport pixels.
    ///
    /// Split from the attributes below because this is the ONLY thing the
    /// binning loop and the per-pixel rejection test read. One sixteen-byte
    /// load, fully coalesced, and a pixel that falls outside the capsule — which
    /// is most of them — never touches the rest.
    LPBufferSpanGeometry     = 7,
    /// Per span, `LPSpanAttributes`: the path it belongs to, where it starts
    /// along that path, and where its illumination samples live. Read only once
    /// a pixel is actually inside the capsule.
    LPBufferSpanAttributes   = 8,
    /// Per SPAN, `float4(x, y, turnStrength, present)` in viewport pixels: the
    /// flare where this span's END joins the next one, or `present == 0` where
    /// the path runs straight through or stops.
    ///
    /// **Indexed by span, which is what saves a whole prefix sum.** A corner is a
    /// property of a junction between two spans, and every junction belongs to
    /// exactly one incoming span, so numbering corners by that span gives a
    /// dense, deterministic index for free. Compacting them into their own array
    /// would need a second scan over the vertices and would buy nothing — the
    /// binning loop skips an absent corner in one compare.
    LPBufferCorners          = 9,
    /// `LPCounter` slots: the span and path totals the build produced. Written on
    /// the GPU and never read back by the CPU.
    LPBufferCounters         = 10,
    /// Tile count x `LP_SPAN_BIN_CAPACITY` span indices, ascending within a bin.
    LPBufferSpanBins         = 11,
    LPBufferSpanBinCounts    = 12,
    LPBufferCornerBins       = 13,
    LPBufferCornerBinCounts  = 14,
    /// Span count x `LP_SAMPLES_PER_SPAN_MAX` of premultiplied linear RGB.
    LPBufferIllumination     = 15,
    /// Whatever settings the pass in question needs. One slot, because no pass
    /// ever wants two of them.
    LPBufferSettings         = 16,
} LPBufferIndex;

typedef enum {
    LPTextureSource      = 0,
    LPTextureDestination = 1,
    LPTexturePalette     = 2,
    LPTextureScene       = 3,
    /// Five consecutive slots, one per bloom level.
    LPTextureBloom       = 4,
    /// The two downsampled copies of the scene the edge defocus reads. After
    /// the bloom levels, because those have to stay consecutive.
    LPTextureDefocusNear = 9,
    LPTextureDefocusFar  = 10,
} LPTextureIndex;

/// The slots in `LPBufferCounters`.
typedef enum {
    LPCounterSpanCount = 0,
    LPCounterPathCount = 1,
    LPCounterSlotCount = 2,
} LPCounter;


/// What one cell holds. Two bits, sixteen cells to a word.
///
/// The names are the characters, because that is what the pattern is: the
/// reference is a "10 PRINT" maze, and a cell holding `/` next to a cell holding
/// `\` is a corner in exactly the way the BASIC one-liner meant it.
typedef enum {
    LPCellEmpty     = 0,
    /// `/` — from the cell's bottom-left corner to its top-right.
    LPCellForward   = 1,
    /// `\` — from the cell's top-left corner to its bottom-right.
    LPCellBackward  = 2,
} LPCellState;

/// The end of a walk. Not zero, because zero is a perfectly good half-edge.
#define LP_HALF_EDGE_NONE          0xFFFFFFFFu

// ─── Shared records ───────────────────────────────────────────────────────
// Deliberately plain floats rather than simd vectors: identical layout and
// stride under Swift, C and MSL with no alignment surprises.

/// Everything about a span except where its two ends are.
///
/// Sixteen bytes, and every field is needed the moment a pixel proves to be
/// inside the capsule — which is why these four live together while the
/// endpoints live apart. See `LPBufferSpanGeometry`.
///
/// Note what is NOT here: where this span's illumination samples live. Every
/// span in the lattice is exactly one cell diagonal long, so the sample stride
/// is the same for all of them and `spanIndex * samplesPerSpan` finds them
/// without a table. That is the second thing the static lattice pays for — a
/// per-span sample offset would need its own prefix sum over the whole build.
typedef struct {
    /// Which path this span belongs to, and therefore which pulses can light it.
    unsigned int pathIndex;
    /// Which step along that path this is, zero-based — in the low 24 bits — and
    /// in bit 24, WHICH END of the cell the route entered from.
    ///
    /// The entry end is what lets a runner that arrives on this cell by some
    /// other means work out whether its own walk runs with the route's arc or
    /// against it. Before runners could detour they always agreed, because a
    /// runner only ever moved along the route it was on; now one can step onto a
    /// route from the side and travel it backwards.
    ///
    /// Packed rather than given its own word because this struct is read in the
    /// innermost loop of the raster kernel and a step index needs three bytes at
    /// the very most — a route of sixteen million spans is not reachable at any
    /// resolution this runs at.
    unsigned int stepIndex;
    /// How far along the path this span's start is, in pixels. The pulse
    /// envelope is a function of this and nothing else, which is what lets a
    /// pulse cross a corner without knowing that corners exist.
    float arcStartPixels;
    /// The whole path's length, copied here rather than looked up.
    ///
    /// It costs four bytes a span and saves a DEPENDENT load in the illumination
    /// kernel — `pathLengths[attributes.pathIndex]` cannot issue until the
    /// attribute load has returned, and that is a full round trip stalling every
    /// thread in the group. Duplication is the cheaper side of that trade by a
    /// wide margin.
    float pathLengthPixels;
    /// This span's layer pitch as a multiple of layer 0's.
    ///
    /// **The only thing downstream needs to know about layers.** Everything that
    /// scales with a layer's pitch — the core and halo sigmas, the support
    /// radius, the span's own length, the size of the particle travelling along
    /// it — is layer-0's value times this. Carrying the scale on the span rather
    /// than the layer index means the raster kernel never indexes a per-layer
    /// table, and the spans of all three layers can sit packed in one array in
    /// whatever order the scan produced.
    float pitchScale;
    /// How bright this layer is, relative to layer 0. See
    /// `LP_LAYER_RADIANCE_FALLOFF`.
    float radianceScale;
    /// How fast the particle on this span's path runs, relative to layer 0, and
    /// how long this layer's visibility cycle is.
    ///
    /// Both are per-LAYER values, and they ride on the span for the same reason
    /// `pitchScale` does: `kernel_illuminate_spans` has no layer index and is not
    /// going to grow one. Putting them on `LPLayerGeometry` alone would be a
    /// no-op — nothing downstream of the build can read it.
    float speedScale;
    float keepPeriodSeconds;
} LPSpanAttributes;

/// One runner's journey: where it is going, how long it is, and how far along.
///
/// **The first three fields are STATIC for the whole journey.** A runner is a
/// start point, an end point and a length, and those do not change until it
/// dissolves — at which point the generation advances and all three are drawn
/// again for a new trip somewhere else. That is the whole model, and having it
/// written down as a struct is what makes it inspectable rather than implied: a
/// runner at several times inside one generation and asserts the three are
/// identical, rather than inferring it from how the picture looks.
///
/// `headDistancePixels` is the fourth kind of field and the only one that moves:
/// it is recomputed every frame from the clock and is what carries the runner
/// along the path it found.
///
/// **This is a materialised view, not state.** It is written every frame from
/// the same hashes the walk uses and nothing in the render path reads it back,
/// so a frame remains a pure function of `(seed, size, time)`. Making it real
/// mutable state would buy respawn at the exact instant of arrival and would
/// cost the ability to render time `t` without having rendered `t - 1`, which is
/// what makes the same seed and time reproduce byte for byte across processes.
typedef struct {
    /// Fixed for the journey. Cell indices into the lattice.
    unsigned int startCell;
    unsigned int endCell;
    /// Fixed for the journey: how long the moving light is, in PIXELS. The
    /// polyline runs back this far from the head along the path it walked.
    float lengthPixels;
    /// Recomputed every frame — the one field that moves.
    float headDistancePixels;
    /// How many steps of the traversal have been walked, backtracks included.
    unsigned int pathSteps;
    /// `LPRunnerRunning`, `LPRunnerArrived` or `LPRunnerEnclosed`.
    unsigned int state;
} LPRunnerJourney;

/// What a journey is doing. `Enclosed` is the case the search cannot solve: the
/// runner is walled in by closed cells and dissolves where it stands rather than
/// pretending to reach an end point it cannot get to.
enum {
    LPRunnerRunning  = 0,
    LPRunnerArrived  = 1,
    LPRunnerEnclosed = 2,
};

#define LP_STEP_INDEX_MASK             0x00FFFFFFu
#define LP_STEP_ENTRY_ENDPOINT_SHIFT           24u

/// No route. Not zero, because zero is a perfectly good path index.
#define LP_RUNNER_NO_PATH          0xFFFFFFFFu

/// One stretch of one runner's dash lying on one route.
///
/// **A runner is no longer a point on a route, it is a chain of these.** Once a
/// runner can detour round a closed cell it stops belonging to a single route:
/// its dash may straddle the one it was on, the one it stepped across to, and
/// whatever it found after that. So the thing the illumination pass looks up is
/// no longer "the runners on this route" but "the stretches of dash on this
/// route", and a runner contributes up to `LP_RUNNER_TRAIL_SEGMENTS` of them.
///
/// The runner's own numbers — where its head is, how long its dash is, what
/// colour — are COPIED into every segment rather than reached through a runner
/// index. It costs a few bytes per segment and saves the innermost loop in the
/// project a dependent load per runner per sample.
typedef struct {
    /// The route this stretch lies on, or `LP_RUNNER_NO_PATH` for an unused slot.
    unsigned int pathIndex;
    /// The arc range it covers on that route, low first — arc is a position on
    /// the ROUTE and does not know which way the runner is going.
    float arcLowPixels;
    float arcHighPixels;
    /// How far along its own WALK the runner was at `arcLowPixels`, and which
    /// way its walk distance runs against the route's arc. The two spaces differ
    /// because a runner can join a route travelling either way along it:
    ///
    ///     walkDistance(arc) = distanceAtArcLow + arcDirection * (arc - arcLow)
    float distanceAtArcLow;
    float arcDirection;
    /// The runner's state, duplicated. See the note above.
    float headDistance;
    float dashLengthPixels;
    float radiance;
    float hueOffsetDegrees;
    float pitchScale;
} LPRunnerSegment;

/// One layer's grid.
typedef struct {
    unsigned int seed;
    unsigned int latticeColumns;
    unsigned int latticeRows;
    unsigned int cellCount;
    unsigned int vertexColumns;
    unsigned int vertexRows;
    unsigned int halfEdgeCount;
    /// The pitch, and where cell (0,0)'s top-left corner sits. The origin is
    /// negative by up to a pitch: the grid is laid out to overhang the viewport
    /// on all sides, so a wire never terminates in mid-air at the frame edge.
    float cellPitchPixels;
    float latticeOriginXPixels;
    float latticeOriginYPixels;
    float pitchScale;
    float radianceScale;
    float speedScale;
    float keepPeriodSeconds;
} LPLayerGeometry;

/// What the build kernels need to know about the grids.
///
/// All `LP_LAYER_COUNT` of them in one uniform, so every build kernel is ONE
/// dispatch over all layers rather than one dispatch each. The thread index
/// carries the layer: cell `c` of layer `L` lives at `L * cellsPerLayer + c`, and
/// the same for vertices and half-edges.
///
/// The scan that follows runs over the WHOLE half-edge array, gaps and all, so
/// the path and span indices it hands out are dense and unique across every
/// layer at once. That is why there is no per-layer counter anywhere: after the
/// scan, layers stop existing as an index space and survive only as the
/// `pitchScale` on each span.
typedef struct {
    unsigned int layerCount;
    unsigned int cellsPerLayer;
    unsigned int verticesPerLayer;
    unsigned int halfEdgesPerLayer;
    float straightRunBias;
    float reserved;
    LPLayerGeometry layers[LP_LAYER_COUNT];
} LPLatticeUniforms;

/// What the binning kernels need. Runs on a resize and not otherwise.
///
/// **No span count, no corner count.** Those are read from `LPBufferCounters` by
/// the kernel itself. The CPU never learns how many spans the build produced —
/// every dispatch in this project is sized by the viewport or by a compile-time
/// capacity, so there is not one GPU-to-CPU synchronisation anywhere in the
/// frame path, and nothing ever reads a counter back.
typedef struct {
    unsigned int tileColumns;
    unsigned int tileRows;
    unsigned int tileCount;
    float spanSupportRadiusPixels;
    float cornerSupportRadiusPixels;
} LPBinningUniforms;

/// What the illumination kernel needs. The only per-frame uniform with a clock
/// in it, because it is the only pass whose output changes between frames.
typedef struct {
    unsigned int seed;
    /// Between two and `LP_SAMPLES_PER_SPAN_MAX`, the same for every span.
    ///
    /// The same for every span even though the layers' spans differ in length,
    /// because the sample count is what indexes the illumination buffer and a
    /// per-layer stride would need a per-span base to go with it. The finer
    /// layers are simply sampled more densely than they need to be, which costs
    /// threads that are already nearly free.
    unsigned int samplesPerSpan;
    float timeSeconds;
    /// Layer 0's pitch and span length. Every other layer's is this times the
    /// span's own `pitchScale`.
    float cellPitchPixels;
    float spanLengthPixels;
    float viewportWidthPixels;
    float viewportHeightPixels;
    /// The controls. Everything else the pass needs is a `#define` it reads
    /// directly, because a number nothing can change at runtime has no business
    /// crossing the bus a hundred and twenty times a second.
    float runnerSpeedScale;
    float runnerRadianceScale;
    float hueSweepScale;
    float sparkleStrength;
    /// Multiplies `LP_GRID_GAP_PERIOD_SECONDS`. Larger means the holes in the
    /// board move more slowly.
    float gridGapScale;
    /// What share of the board is missing at any moment, in
    /// `LP_GRID_GAP_SHARE_MINIMUM`..`MAXIMUM`. Already the share and not the
    /// duty — the shader subtracts it from one, and does so in exactly one place.
    float gridGapShare;
    /// The four size classes' counts, as CUMULATIVE runner indices: a runner is
    /// extra-short below the first, short below the second, medium below the
    /// third and long otherwise.
    ///
    /// Cumulative rather than four counts, because the shader's question is
    /// "which bucket is this index in" and a cumulative form answers it in three
    /// compares with no running total. Accumulated on the CPU, which is also
    /// where the four independent counts become the one population below.
    /// The grid's shape, which the walk needs to step from cell to cell and
    /// which nothing else in this uniform block ever wanted.
    unsigned int latticeColumns;
    unsigned int latticeRows;
    unsigned int cumulativeCountTiny;
    unsigned int cumulativeCountShort;
    unsigned int cumulativeCountMedium;
    /// The SUM of the four counts, up to `LP_RUNNER_POPULATION_MAXIMUM`. Derived
    /// rather than set: there is no master population control, because one would
    /// couple the four independent counts through the back door.
    unsigned int runnerPopulation;
    /// Where cell (0, 0) sits, in pixels. At or left of and above the origin,
    /// because the lattice is built past the frame — see
    /// `LP_LATTICE_OVERHANG_CELLS`.
    ///
    /// The walk is the only thing that ever wanted this, and it wants it for one
    /// reason: without the origin a kernel cannot tell which cells are ON SCREEN,
    /// and a runner whose journey happens in the off-frame margin is a journey
    /// nobody sees. See `LPJourney::visibleWindow`.
    float latticeOriginXPixels;
    float latticeOriginYPixels;
} LPIlluminationUniforms;

/// What the tile kernel needs.
typedef struct {
    unsigned int viewportWidthPixels;
    unsigned int viewportHeightPixels;
    unsigned int tileColumns;
    unsigned int tileRows;
    unsigned int samplesPerSpan;
    /// Precomputed reciprocals of twice the squared sigmas, because the tile
    /// kernel evaluates the profile tens of millions of times a frame and a
    /// division is not free at that rate.
    float inverseTwoCoreSigmaSquared;
    float inverseTwoHaloSigmaSquared;
    float inverseTwoCornerSigmaSquared;
    float spanSupportRadiusPixels;
    float cornerSupportRadiusPixels;
    float aberrationStrength;
    float glowScale;
} LPRasterUniforms;

typedef struct {
    /// Which mip of the chain this dispatch writes, so the kernel can pick its
    /// own texel size without a second uniform slot.
    unsigned int destinationWidth;
    unsigned int destinationHeight;
    float bloomKnee;
} LPBloomUniforms;



typedef struct {
    float viewportWidthPixels;
    float viewportHeightPixels;
    float timeSeconds;
    float exposure;
    float saturation;
    float bloomIntensity;
    float vignetteStrength;
    float vignetteStart;
    float grainStrength;
    float aberrationBloomTexels;
    /// How strong the top and bottom defocus is, 0 or 1. The band's shape is a
    /// compile-time constant — see `LP_EDGE_BLUR_BAND` — so all the toggle has
    /// to do is scale the weight to nothing.
    float edgeBlurStrength;
} LPCompositeUniforms;

#endif /* LPBridge_h */
