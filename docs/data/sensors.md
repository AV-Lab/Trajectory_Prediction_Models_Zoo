# Sensors

Sensor handling is optional. Datasets store file paths and calibration in
`sensors_data`; they do not load image or LiDAR files while constructing a
sample. A dataset without sensors returns `sensors_data=None`.

The complete stored format is defined in the
[data contract](datasets/data_contract.md). In short:

```python
{
    "images": [str, ...],
    "lidar": str | None,
    "calibration": dict | None,
}
```

## Package

| File | Purpose |
|---|---|
| `core/data/sensors/sensor_io.py` | Materializes the complete sensor payload. |
| `core/data/sensors/image_io.py` | Reads supported image files. |
| `core/data/sensors/lidar_io.py` | Reads BIN, PCD, NPY, NPZ, and PLY point clouds as finite XYZ points. |

## Loading

Sensor files are loaded by the dataloader only when `load_sensors=true`.
Materialization preserves the dictionary structure:

```python
{
    "images": [image_array, ...],
    "lidar": point_cloud_array | None,
    "calibration": dict | None,
}
```

The image list remains ordered, and the camera calibration lists use the same
order. LiDAR points have shape `[N, 3]`. Calibration is passed through without
modification.

Visualization accepts either stored paths or already-materialized arrays. When
available, `calibration["lidar_to_world"]` is used to transform LiDAR points
into the world frame.
