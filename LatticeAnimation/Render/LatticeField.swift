import Foundation
import Metal

/// Every buffer in the project, made once.
///
/// **Nothing in this type ever grows.** Each buffer is created at its capacity in
/// `init?` and is the same object for the life of the app: a reseed changes what
/// is written into them, a resize changes how much of the bin arrays is used, and
/// neither changes an address. There is no `append`, no `reserveCapacity`, no
/// reallocation and no per-frame allocation anywhere in the frame path.
///
/// That discipline is worth more than the bytes it saves. A buffer that can grow
/// is a buffer whose address can change, and an address that can change while the
/// GPU is two frames behind reading it is a class of bug that reproduces once a
/// week and never under a debugger.
///
/// ── The invariant the bins depend on ──────────────────────────────────────
///
/// `spanBins` is rewritten IN PLACE on a resize, while frames N-1 and N-2 may
/// still be in flight reading it. Within a command buffer the encoder
/// hazard-tracks that; across command buffers the whole safety argument is that
/// there is ONE queue and everything is submitted in order, so a rebin cannot
/// begin until the frames before it have finished. That argument was already
/// true when the bins were merely appended to; it is load-bearing now that they
/// are rewritten. So: never a second queue, never an asynchronous rebuild, never
/// a reallocation on resize.
final class LatticeField {
    let cellStates: MTLBuffer
    let halfEdgeNext: MTLBuffer
    let halfEdgeKept: MTLBuffer
    let cellOccupied: MTLBuffer
    let pathStartFlags: MTLBuffer
    let pathStartLengths: MTLBuffer
    let pathStartScan: MTLBuffer
    let pathSpanScan: MTLBuffer
    let pathLengths: MTLBuffer
    let spanGeometry: MTLBuffer
    let spanAttributes: MTLBuffer
    let corners: MTLBuffer
    let spanBins: MTLBuffer
    let spanBinCounts: MTLBuffer
    let cornerBins: MTLBuffer
    let cornerBinCounts: MTLBuffer
    let illumination: MTLBuffer
    let runnerJourneys: MTLBuffer
    let runnerSegments: MTLBuffer
    let segmentRoutes: MTLBuffer
    let segmentCounts: MTLBuffer
    let runnerIndices: MTLBuffer
    let runnerBinCounts: MTLBuffer
    let runnerBinOffsets: MTLBuffer

    /// The two the CPU reads. Shared because it has to be — everything else is
    /// private, which on Apple silicon costs nothing and on a discrete GPU is the
    /// difference between a buffer living in video memory and living across the
    /// bus.
    let counters: MTLBuffer

    init?(device: MTLDevice) {
        let cells = LatticeGrid.cellCapacity
        let halfEdges = LatticeGrid.halfEdgeCapacity
        let spans = LatticeGrid.spanCapacity
        let paths = LatticeGrid.pathCapacity
        let tiles = TileGrid.maximumTileCount
        let samples = SpanSampling.maximumPerSpan

        func make(_ length: Int, _ label: String,
                  _ options: MTLResourceOptions = .storageModePrivate) -> MTLBuffer? {
            guard let buffer = device.makeBuffer(length: length, options: options) else {
                return nil
            }
            buffer.label = label
            return buffer
        }

        let uintSize = MemoryLayout<UInt32>.stride
        let float4Size = MemoryLayout<Float>.stride * 4

        guard
            let cellStates = make(cells * uintSize, "lattice cell states"),
            let halfEdgeNext = make(halfEdges * uintSize, "lattice half-edge successors"),
            let halfEdgeKept = make(halfEdges * uintSize, "lattice half-edge keep mask"),
            let cellOccupied = make(halfEdges * uintSize, "lattice cell occupancy"),
            let pathStartFlags = make(halfEdges * uintSize, "lattice path start flags"),
            let pathStartLengths = make(halfEdges * uintSize, "lattice path start lengths"),
            let pathStartScan = make(halfEdges * uintSize, "lattice path index scan"),
            let pathSpanScan = make(halfEdges * uintSize, "lattice span offset scan"),
            let pathLengths = make(paths * MemoryLayout<Float>.stride, "lattice path lengths"),
            let spanGeometry = make(spans * float4Size, "lattice span geometry"),
            let spanAttributes = make(spans * MemoryLayout<LPSpanAttributes>.stride,
                                      "lattice span attributes"),
            let corners = make(spans * float4Size, "lattice corners"),
            let spanBins = make(tiles * TileGrid.spanBinCapacity * uintSize, "tile span bins"),
            let spanBinCounts = make(tiles * uintSize, "tile span bin counts"),
            let cornerBins = make(tiles * TileGrid.cornerBinCapacity * uintSize,
                                  "tile corner bins"),
            let cornerBinCounts = make(tiles * uintSize, "tile corner bin counts"),
            let illumination = make(spans * samples * float4Size, "span illumination"),
            let runnerJourneys = make(Int(LP_RUNNER_POPULATION_MAXIMUM)
                                          * MemoryLayout<LPRunnerJourney>.stride,
                                      "runner journeys"),
            let runnerSegments = make(Int(LP_RUNNER_POPULATION_MAXIMUM)
                                          * Int(LP_RUNNER_TRAIL_SEGMENTS)
                                          * MemoryLayout<LPRunnerSegment>.stride,
                                      "runner trail segments"),
            let segmentRoutes = make(Int(LP_RUNNER_POPULATION_MAXIMUM)
                                         * Int(LP_RUNNER_TRAIL_SEGMENTS) * uintSize,
                                     "trail segment routes"),
            let segmentCounts = make(Int(LP_RUNNER_POPULATION_MAXIMUM) * uintSize,
                                     "trail segments written per runner"),
            let runnerIndices = make(Int(LP_RUNNER_POPULATION_MAXIMUM)
                                         * Int(LP_RUNNER_TRAIL_SEGMENTS) * uintSize,
                                     "trail segments, sorted by route"),
            let runnerBinCounts = make(paths * uintSize, "trail segments per route"),
            let runnerBinOffsets = make(paths * uintSize, "trail segment group offsets"),
            let counters = make(Int(LPCounterSlotCount.rawValue) * uintSize,
                                "build counters")
        else { return nil }

        self.cellStates = cellStates
        self.halfEdgeNext = halfEdgeNext
        self.halfEdgeKept = halfEdgeKept
        self.cellOccupied = cellOccupied
        self.pathStartFlags = pathStartFlags
        self.pathStartLengths = pathStartLengths
        self.pathStartScan = pathStartScan
        self.pathSpanScan = pathSpanScan
        self.pathLengths = pathLengths
        self.spanGeometry = spanGeometry
        self.spanAttributes = spanAttributes
        self.corners = corners
        self.spanBins = spanBins
        self.spanBinCounts = spanBinCounts
        self.cornerBins = cornerBins
        self.cornerBinCounts = cornerBinCounts
        self.illumination = illumination
        self.runnerJourneys = runnerJourneys
        self.runnerSegments = runnerSegments
        self.segmentRoutes = segmentRoutes
        self.segmentCounts = segmentCounts
        self.runnerIndices = runnerIndices
        self.runnerBinCounts = runnerBinCounts
        self.runnerBinOffsets = runnerBinOffsets
        self.counters = counters
    }

}
