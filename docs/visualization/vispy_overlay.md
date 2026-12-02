# VisPy Overlay

`gui/visualization/vispy_overlay.py` contains `OverlayController`. It draws and
manages the two-dimensional interface placed over the visualization canvas.

## Responsibilities

- Scenario dropdown and selection.
- Inspect, playback, and frame-navigation controls.
- Context-agent, category, and trajectory filters.
- Camera-view buttons.
- LiDAR point-size and range sliders.
- Dataset loading, buffering, and error messages.
- Scenario, object, and metric statistics.
- Object information shown while hovering.

Prediction metrics are displayed only when they are present. Dataset
exploration therefore shows scenario and object information without empty
ADE/FDE or worst-object sections.

The overlay translates pointer positions into controls and slider values, then
calls methods on the owning `VispyInspectionWindow`. It does not load frames or
modify scene geometry itself.

Controls are reused across layouts to avoid repeatedly creating VisPy text and
rectangle objects. Their enabled, checked, hovered, and pressed appearances are
updated from the current window state.
