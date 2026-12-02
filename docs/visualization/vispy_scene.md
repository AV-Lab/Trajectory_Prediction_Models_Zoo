# VisPy Scene

`gui/visualization/vispy_scene.py` contains `SceneVisualLayer`. This class owns the
actual VisPy image, marker, and line objects displayed in the canvas.

## Visuals

The scene creates and reuses visuals for:

- camera images;
- LiDAR points;
- ego and current-agent markers;
- map layers;
- observed, ground-truth, and predicted trajectories;
- covariance outlines;
- agent and ego bounding boxes.

## Applying a Frame

`apply_draw_data()` applies a complete prepared frame. For responsive updates,
`iter_apply_draw_data()` yields between visual groups so the window can commit
a large frame incrementally.

When only agent visibility or filtering changes and the world origin is still
valid, `apply_agent_data()` updates agent visuals without rebuilding static
image, LiDAR, ego, or map content.

The scene never reads a dataset sample directly. It expects renderer-ready
arrays produced by `FrameDataBuilder`.

