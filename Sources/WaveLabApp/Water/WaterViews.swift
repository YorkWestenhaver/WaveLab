import simd
import WaveLabCore

/// How the app draws one `WaterView` and what the pointer does over it.
@MainActor
struct WaterViewHandler {
    /// True when dragging turns the camera and only a right-click reaches the
    /// water; false when a click or drag disturbs the water directly.
    let orbitsOnDrag: Bool
    let makeDrawer: (WaterSession, AppModel, RenderKit) -> (any PaneDrawer)?
    /// Where a point of the pane, given in [0, 1] from its top left, meets
    /// the water, in metres from the centre of the box. Nil when it misses.
    let boxPoint: (WaterSession, _ x: Double, _ y: Double, _ aspect: Double) -> SIMD2<Float>?
}

/// Every view the Water page can draw. To add one: write its drawer and its
/// shader file, and add an entry here.
@MainActor
let waterViews: [WaterView: WaterViewHandler] = [
    .surface: WaterViewHandler(orbitsOnDrag: true,
                               makeDrawer: { WaterSurfaceDrawer(session: $0, app: $1, kit: $2) },
                               boxPoint: { WaterSurfaceDrawer.boxPoint(session: $0, paneX: $1, paneY: $2, aspect: $3) })
]
