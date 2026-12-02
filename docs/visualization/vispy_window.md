# VisPy Window

`gui/visualization/vispy_window.py` contains `VispyInspectionWindow`, the main
interactive visualization window. It coordinates the other visualization
components but does not itself construct trajectory or box geometry.

## Responsibilities

- Create the VisPy canvas and main view.
- Connect keyboard, mouse, timer, and close events.
- Start asynchronous dataset loading.
- Select scenarios and move between their frames.
- Apply agent-category, motion-pattern, and context-agent filters.
- Start, stop, and buffer playback.
- Request frame preparation in background workers.
- Cache inspected frames and prepared draw payloads.
- Coordinate the scene, overlay, frame builder, and camera controller.

## Main Lifecycle

```text
construct window
→ start dataset loading
→ select scenario
→ request current frame
→ prepare frame in worker
→ apply draw payload incrementally
→ prefetch following frames
```

The generation counter prevents results from an older scenario or request from
being committed after the user has moved elsewhere.

## Caching and Playback

`frame_result_cache` retains up to 96 inspected frames. `draw_payload_cache`
retains up to 128 renderer-ready payloads. Both are bounded and discard the
least recently used entry when full.

The prefetch worker prepares the next 12 frames. During playback, the window
shows `Buffering...` if the number of consecutive ready frames falls below the
low watermark of three. The high watermark is 12.

The cache key includes the scenario, frame offset, visualization settings, and
active filters where required. This prevents a payload prepared for one view
from being reused incorrectly in another.

## User Interaction

The window handles scenario selection, previous/next frame actions, playback,
context visibility, filters, LiDAR sliders, camera shortcuts, mouse dragging,
zooming, and object hover detection. Visible controls and text are delegated to
`OverlayController`; camera operations are delegated to `CameraController`.

