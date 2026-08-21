# TrajZooDataset

`TrajZooDataset` reads datasets that have been converted into TrajZoo's
persistent `trajzoo_v1` pickle format. It validates the complete stored file,
checks that object categories are already canonical, and constructs the same
canonical scene-window samples returned by native dataset classes.

> **Memory behavior:** `TrajZooDataset` is eager. It loads the complete split
> pickle, validates all scenarios, constructs every valid overlapping scene
> window during initialization, and stores all resulting samples in memory.
> It is intended for smaller converted datasets. Large datasets should normally
> use a native dataset class with lazy sample references. Image and LiDAR files
> remain path-based until a dataloader explicitly loads them.

## Input and output formats

| Stage | Format |
| --- | --- |
| Input | Persistent `trajzoo_v1` pickle containing scenarios and chronological scene states. |
| Output | Canonical TrajZoo scene-window sample containing objects with `past_traj`, `current_state`, and `future_traj`. |

The dataset expects one file per split:

```text
<root>/train.pkl
<root>/val.pkl
<root>/test.pkl
```

Each input pickle stores chronological scene states rather than preconstructed
trajectory windows:

```text
trajzoo_v1 pickle
└── dataset name and FPS
    └── scenarios
        └── chronological scenes
            └── ego, sensors, map, metadata, and object states
```

The dataset maps that stored format to the canonical model-facing format:

```text
chronological per-scene object states
→ observation window
→ past_traj + current_state + future_traj
→ canonical scene-window sample
```

The stored input uses `state.center`, `state.heading`, `state.velocity`, and
`state.bbox` for each object at one timestamp. The output separates those
states into `past_traj`, `current_state`, and `future_traj`. Map, sensor, ego,
and scene metadata are taken from the current scene. The complete input and
output structures are defined in the
[data integration contract](data_contract.md).

The converter must write a positive `fps` and a finite, strictly increasing
`timestamp_seconds` for every scene. Converted trajectories are not resampled.

## Parameters

Defaults are defined in `training/registry/specs/datasets/trajzoo.yaml`.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Directory containing the converted `<split>.pkl` files. |
| `split` | Required | Split filename stem, such as `train`, `val`, or `test`. |
| `obs_len` | `10` | Maximum observation length, including the current scene. Accepts points or duration syntax. |
| `pred_len` | `20` | Maximum number of future scenes. Accepts points or duration syntax. |
| `native_fps` | `null` | `null` uses the converter's stored `fps`; an explicit value must match it. |
| `sample_fps` | `null` | Must be `null` or match the stored `fps`; converted trajectories are not resampled. |
| `min_obs_len` | `-1` | Minimum observation length; `-1` requires the full `obs_len`. |
| `min_pred_len` | `-1` | Minimum consecutive future length; `-1` requires the full `pred_len`. |
| `sliding_window` | `1` | Stride between consecutive current-scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of scenarios retained. |
| `sample_seed` | `42` | Seed used for deterministic scenario selection. |
| `max_scenarios` | `null` | Optional cap on retained scenarios that produce at least one valid window. |
| `load_map` | `false` | Return the validated current-scene map in output samples. |

## Functions

### Initialization and loading

| Function | Description |
| --- | --- |
| `__init__()` | Eagerly loads and validates the complete split pickle, then constructs and stores every valid sample. |
| `_validate_parameters()` | Validates dataset configuration such as `max_scenarios`. |
| `_resolve_split_path()` | Resolves `<root>/<split>.pkl`. |
| `_load_file()` | Loads and validates the selected pickle. |

### Contract validation

| Function | Description |
| --- | --- |
| `_validate()` | Validates the complete `trajzoo_v1` payload. |
| `_validate_scenario()` | Validates scenario identity, scene identity, and chronological timestamps. |
| `_validate_scene()` | Validates one scene and its context fields and objects. |
| `_validate_object()` | Validates one object's identity, flags, and state. |
| `_validate_state()` | Validates the shared object/ego kinematic state. |
| `_validate_ego_state()` | Validates the optional ego-state wrapper. |
| `_validate_sensors_data()` | Validates sensor paths and calibration matrices. |
| `_validate_map_data()` | Validates the complete vector-map contract. |

### Map validation

| Function | Description |
| --- | --- |
| `_validate_map_lane()` | Validates one lane and its topology fields. |
| `_validate_map_polygon()` | Validates one typed map polygon. |
| `_validate_map_polyline()` | Validates one typed map polyline. |
| `_validate_map_id_list()` | Validates a list of lane identifiers. |
| `_validate_map_type()` | Checks a map type against its allowed values. |
| `_validate_turn_direction()` | Validates an optional turn direction. |
| `_validate_unique_map_ids()` | Rejects duplicate feature identifiers. |
| `_validate_lane_references()` | Rejects topology references to missing lanes. |
| `_validate_optional_str()` | Validates an optional non-empty string. |
| `_validate_optional_bool()` | Validates an optional Boolean value. |

### General validation helpers

| Function | Description |
| --- | --- |
| `_require_keys()` | Requires specified dictionary keys. |
| `_require_type()` | Requires a specified Python type. |
| `_validate_non_empty_string()` | Rejects empty identifiers and paths. |
| `_validate_positive_number()` | Validates positive finite values such as FPS. |
| `_validate_finite_number()` | Validates finite numeric values such as timestamps. |
| `_validate_xy_points()` | Validates finite two-dimensional points. |
| `_validate_matrix()` | Validates calibration matrix dimensions and values. |

### Window and sample construction

| Function | Description |
| --- | --- |
| `_build_samples()` | Builds windows across the selected scenarios. |
| `_build_scenario_samples()` | Builds every valid window for one scenario. |
| `_build_sample()` | Constructs one canonical scene-window sample. |
| `_build_object()` | Constructs one agent's past, current, and future trajectory. |
| `__getitem__()` | Returns one preconstructed canonical sample. |

### Stored-field access

| Function | Description |
| --- | --- |
| `_objects_by_track()` | Indexes a scene's objects by track ID. |
| `_center()` | Returns `state.center`. |
| `_heading()` | Returns optional `state.heading`. |
| `_velocity()` | Returns optional `state.velocity`. |
| `_bbox()` | Returns optional `state.bbox`. |

Temporal index construction, sequence-length parsing, scenario subsampling,
and `__len__()` are inherited from `BaseTrajectoryDataset`.

## Format summary

### Expected input

The split pickle must contain this `trajzoo_v1` structure:

```python
{
    "format": "trajzoo_v1", # Required format identifier.
    "dataset": str,         # Dataset name recorded by the converter.
    "fps": float,           # Positive sampling frequency written by the converter.
    "scenarios": [          # Independent temporal sequences.
        {
            "scenario_id": str, # Unique scenario identifier.
            "scenes": [          # Scenes in chronological order.
                {
                    "scene_id": str, # Unique scene identifier within the scenario.
                    "timestamp_seconds": float, # Strictly increasing scene time.
                    "ego_state": dict | None,    # Ego format defined in the data contract.
                    "sensors_data": dict | None, # Sensor format defined in the data contract.
                    "map_data": dict | None,     # Map format defined in the data contract.
                    "metadata": dict | None,     # Dataset-specific scene data.
                    "objects": [
                        {
                            "track_id": str,    # Stable within the scenario.
                            "agent_class": str, # Canonical TrajZoo category.
                            "target_agent": bool,   # Whether this agent is predicted.
                            "use_as_past": bool,    # Whether its history is model input.
                            "use_as_context": bool, # Whether it provides scene context.
                            "metadata": {
                                "raw_class": str, # Original dataset category.
                                # Optional [center_x, center_y, width, height].
                                "image_bbox": list[float] | None,
                                # Other optional object metadata.
                            },
                            "state": {
                                "center": list[float],          # Required [x, y].
                                "heading": float | None,        # Optional radians.
                                "velocity": list[float] | None, # Optional [vx, vy].
                                # Optional [cx, cy, cz, length, width, height].
                                "bbox": list[float] | None,
                            },
                        },
                    ],
                },
            ],
        },
    ],
}
```

### Produced output

Each dataset item is mapped to this canonical TrajZoo scene-window structure:

```python
{
    "sample_id": str,      # Unique window identifier.
    "scenario_id": str,    # Source scenario identifier.
    "scene_id": str,       # Current observation scene identifier.
    "ego_state": dict | None,    # Ego state from the current scene.
    "sensors_data": dict | None, # Sensor data from the current scene.
    "map_data": dict | None,     # Current-scene map when load_map=True.
    "metadata": {
        "dataset": str,
        "timestamp_seconds": float,
        # Additional current-scene metadata.
    },
    "objects": [
        {
            "track_id": str,
            "agent_class": str, # Validated canonical category, returned unchanged.
            "target_agent": bool,
            "use_as_past": bool,
            "use_as_context": bool,
            "past_traj": list[list[float]],       # Up to obs_len - 1 [x, y] points.
            "past_heading": list[float | None],
            "past_velocity": list[list[float] | None],
            "current_state": {
                "center": list[float],
                "heading": float | None,
                "velocity": list[float] | None,
                # Optional [cx, cy, cz, length, width, height].
                "bbox": list[float] | None,
            },
            "future_traj": list[list[float]],     # Up to pred_len [x, y] points.
            "future_heading": list[float | None],
            "future_velocity": list[list[float] | None],
            "metadata": {
                "raw_class": str,
                # Optional [center_x, center_y, width, height].
                "image_bbox": list[float] | None,
            },
        },
    ],
}
```
