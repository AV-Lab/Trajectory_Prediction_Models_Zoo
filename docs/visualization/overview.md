# Visualization Overview

TrajZoo's inspection GUI turns a canonical dataset sample into an interactive
VisPy view. The visualization code is divided by responsibility so that data
loading, drawing preparation, rendering, controls, and camera movement remain
separate.

```text
Dataset sample
    ↓
visualization adapters
    ↓
FrameDataBuilder
    ↓
renderer-ready NumPy arrays
    ↓
SceneVisualLayer
    ↓
VisPy canvas
```

`VispyInspectionWindow` coordinates the complete process. It requests frames,
applies user filters, manages playback, caches prepared results, and sends draw
data to the scene. `OverlayController` handles the visible controls and text,
while `CameraController` manages the viewpoint.

## Files

| File | Purpose |
| --- | --- |
| `adapters/` | Converts canonical ego, sensor, and map fields into visualization inputs. |
| `vispy_window.py` | Main window, events, playback, asynchronous preparation, and caching. |
| `vispy_frame.py` | Converts an inspected frame into NumPy arrays ready for VisPy. |
| `vispy_scene.py` | Owns the VisPy visual objects and applies prepared arrays to them. |
| `vispy_overlay.py` | Draws controls, statistics, status messages, sliders, and hover text. |
| `vispy_camera.py` | Controls camera orientation, movement, zoom, and follow behavior. |
| `vispy_utils.py` | Shared styles, constants, geometry helpers, and backend setup. |

## Loading and Rendering

Dataset construction and frame preparation run outside the interactive render
path where possible. When a frame is requested:

1. The scenario provider materializes the canonical sample.
2. The dataset explorer creates inspection items and statistics.
3. The window applies category, motion, and context-agent filters.
4. The frame builder creates local drawing arrays.
5. The scene updates the existing VisPy visuals.

The scene reuses visual objects rather than creating new lines and markers for
every frame.

## Frame Buffers

The window maintains two bounded least-recently-used caches:

| Cache | Capacity | Stored value |
| --- | ---: | --- |
| Frame-result cache | 96 | Inspected frame returned by the scenario provider. |
| Draw-payload cache | 128 | Prepared NumPy arrays ready to apply to the scene. |

The two caches avoid both dataset reloading and repeated geometry conversion.
Changing the scenario invalidates outdated work.

Playback also prefetches upcoming frames in a background thread. It prepares
up to 12 frames ahead, starts buffering when fewer than three consecutive
frames are ready, and resumes when the forward buffer is ready. These limits
keep playback smooth without allowing memory use to grow without bound.

Dataset-level recording caches are separate. They avoid repeatedly parsing a
large source recording, while the GUI caches above avoid repeatedly preparing
individual displayed frames.

