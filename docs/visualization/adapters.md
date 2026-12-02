# Visualization Adapters

Visualization adapters convert canonical TrajZoo sample fields into the small,
renderer-ready structures used by the GUI. They do not modify dataset samples
or define a second data contract.

The adapters are located in `gui/visualization/adapters/`.

| File | Input | Output | Responsibility |
| --- | --- | --- | --- |
| `context.py` | One canonical sample and a visualization mode | Complete renderer context | Selects the requested image, LiDAR, map, and ego data and reports unavailable modalities. |
| `ego.py` | Canonical `ego_state` | Flat ego rendering state | Extracts the ego center, heading, and optional six-value 3D bounding box. |
| `lidar.py` | Canonical `sensors_data` | Finite world-frame XYZ points | Loads LiDAR when needed, applies `lidar_to_world`, and limits the point count for rendering. |
| `map.py` | Canonical `map_data` | Map-layer polylines | Converts lanes, polygons, and polylines into geometry grouped by renderer layer. |

## Context Adapter

`build_visualization_context(sample, mode, load_lidar)` is the entry point used
by the GUI. Supported modes are defined by `VIZ_MODES`:

```text
trajectory
image
lidar
hd_map
lidar_hd_map
```

The returned dictionary contains the selected image, point cloud, map layers,
ego state, and user-facing messages. Modalities not required by the selected
mode remain empty.

## Ego Adapter

`ego_state_for_visualization(ego_state)` converts the nested canonical ego
state into:

```python
{
    "center": [x, y],
    "heading": float | None,
    "bbox": [cx, cy, cz, length, width, height] | None,
}
```

It returns `None` for datasets without an ego vehicle.

## LiDAR Adapter

`load_lidar_points(sensors_data)` accepts either a LiDAR file path or an
already-loaded point array. It keeps finite XYZ coordinates, applies the
optional `calibration.lidar_to_world` transform, and deterministically limits
large clouds to 60,000 points for responsive rendering.

## Map Adapter

The map adapter exposes two main operations:

| Function | Returns |
| --- | --- |
| `has_map_data()` | Whether the sample contains renderable vector-map geometry. |
| `map_layers_from_data()` | Polylines grouped into lanes, boundaries, road lines, road edges, crosswalks, drivable areas, speed bumps, driveways, and stop signs. |

Polygon outlines are closed when necessary. Invalid or non-finite geometry is
ignored before it reaches the renderer.

Camera images do not require a separate adapter. `context.py` selects the first
available image from the ordered canonical `sensors_data.images` list, and the
renderer displays it directly.
