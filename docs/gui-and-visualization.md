# Visualization & GUI

TrajZoo includes a VisPy-based 3D rendering engine and an interactive GUI
for browsing scenes and inspecting model predictions.

## GUI

`gui/` — an interactive app for exploring datasets and predictions.

| File | Role |
|---|---|
| `app.py` | Entry point for the GUI application |
| `explorer.py` | Scene browsing / exploration view |
| `prediction.py` | Prediction visualization view |
| `runner.py` | Runs a model against loaded scenes |
| `scene_index.py` | Indexes available scenes for fast lookup |
| `scene_provider.py` | Supplies scene data to the GUI |
| `validate.py` | Validation utilities for the GUI layer |

Launch it with:

```bash
python -m gui.app
```

From there you can browse scenes, run a selected model, and visually compare
predicted trajectories against ground truth.

## Visualization engine

`visualization/` — the underlying rendering layer, built on
[VisPy](https://vispy.org/) for GPU-accelerated 3D graphics.

| File | Role |
|---|---|
| `vispy_window.py` | Top-level window management |
| `vispy_scene.py` | Scene graph setup |
| `vispy_camera.py` | Camera controls (pan/zoom/orbit) |
| `vispy_frame.py` | Per-frame rendering logic |
| `vispy_overlay.py` | Overlays (trajectories, predictions, labels) |
| `vispy_support.py` | Shared rendering utilities |

## Adapters

`visualization/adapters/` translate different data modalities into
renderable scene content:

| Adapter | Renders |
|---|---|
| `lidar.py` | Point cloud data |
| `image.py` | Camera imagery |
| `map_vector.py` | Vectorized HD map elements (lanes, crosswalks, etc.) |
| `ego.py` | Ego-vehicle framing/pose |
| `context.py` | Scene/agent context overlays |
| `visualization_modes.py` | Defines available `--viz_mode` options |

## Viz modes used by `explore.py`

- `trajectory` — plain trajectory overlay, no map/sensor data
- `hd_map` — trajectories overlaid on a vectorized HD map
- `lidar_hd_map` — lidar point cloud + HD map + trajectories
- `lidar` — lidar point cloud + trajectories, no map

```bash
python explore.py --dataset nuscenes --data_path /path/to/nuScenes \
  --split train --obs_len 4 --pred_len 10 --viz_mode lidar_hd_map
```

## Building a custom view

To add a new visualization mode: implement a new adapter under
`visualization/adapters/` following the pattern of an existing one, then
register it in `visualization_modes.py` so it's selectable via `--viz_mode`.
