# SceneLoader

`SceneLoader` batches canonical scene-window samples while preserving the
grouping between agents that belong to the same scene. It is used by models
that need agent interaction, map context, ego state, or sensor data.

The source dataset must return the canonical structure described in the
[data integration contract](../datasets/data_contract.md). `SceneLoader` does
not construct trajectories, assign agent roles, or pad tensors. The dataset
performs trajectory construction and role assignment, while the model's
preprocessor performs tensor conversion and padding.

## Agent selection

Every canonical object already contains these required role fields:

```python
obj["target_agent"]
obj["use_as_past"]
obj["use_as_context"]
```

The loader applies the following selection rule:

```python
include = obj["target_agent"] and obj["use_as_past"]

if include_context_agents:
    include = include or obj["use_as_context"]
```

Therefore:

| `include_context_agents` | Objects returned for each scene |
| --- | --- |
| `false` | Prediction targets whose history may be used as model input. |
| `true` | Those prediction targets plus every object assigned a context role by the dataset. |

The loader never changes the three role flags. `target_agent` continues to
identify which returned agents are supervised and evaluated; context agents
remain available to interaction modules without becoming prediction targets.

## Scene batching

`batch_size` counts scenes, not agents. For example, if three scenes contain
4, 7, and 2 selected agents and `batch_size=3`, one batch contains three
separate object lists:

```text
batch
├── scene 0: 4 objects
├── scene 1: 7 objects
└── scene 2: 2 objects
```

The loader does not pad these lists to seven agents. Each model preprocessor
determines its batch maximum and creates tensors and masks appropriate for that
model.

The original object position is retained in `selected_indices`. This allows a
model prediction for a selected agent to be mapped back to the corresponding
object in the complete canonical sample.

## Sensor loading

By default, `sensors_data` retains the file paths supplied by the dataset. When
`load_sensors=true`, the loader replaces image paths with image arrays and the
LiDAR path with an XYZ point array. Calibration is preserved unchanged, and
the overall sensor dictionary keeps the canonical format described in the
[sensor documentation](../sensors.md).

Sensor loading occurs during collation, so configured dataloader workers can
load sensor files outside the main training process.

## Parameters

Defaults are defined in `training/registry/specs/dataloaders/scene.yaml`.

| Parameter | Default | Description |
| --- | ---: | --- |
| `dataset` | Injected | Dataset returning canonical scene-window samples. It is supplied by the training or inference pipeline rather than YAML. |
| `batch_size` | `32` | Number of scenes in one batch. The final batch may contain fewer scenes. |
| `shuffle` | `false` | Shuffle the source scene samples. Training normally enables it, while evaluation disables it. |
| `num_workers` | `4` | Number of worker processes used to load and collate scenes. `0` performs this work in the main process. |
| `load_sensors` | `false` | Materialize referenced camera images and LiDAR data during collation. |
| `include_context_agents` | `false` | Add objects marked `use_as_context=true` to the target objects already selected for each scene. |

## Functions

| Function | Inputs | Output |
| --- | --- | --- |
| `__init__()` | `dataset`, `batch_size`, `shuffle`, `num_workers`, `load_sensors`, and `include_context_agents`. | Initializes the PyTorch dataloader with SceneLoader's collation function. |
| `_collate_fn()` | Canonical scene samples selected for one batch. | Loads optional sensor files and returns the arranged scene-layout batch. |
| `_sample_id()` | One canonical sample and its index within the batch. | The sample ID, scenario ID fallback, or a generated batch-local identifier. |
| `_batch_metadata()` | Canonical samples in batch order. | Aligned sample identifiers, complete samples, ego states, sensor data, maps, and metadata. |
| `arrange_samples()` | Canonical samples in batch order. | The complete scene-layout batch with selected agents and alignment information. |

Iteration, batch counting, multiprocessing, shuffling, and final partial-batch
behavior are provided by PyTorch's `DataLoader`.

## Returned batch format

The loader returns nested Python dictionaries and lists. No trajectory or
agent dimension is padded at this stage.

```python
{
    "layout": "scene",

    # Complete canonical samples in batch order. These retain every original
    # object and all optional scene-level context.
    "samples": list[dict],

    # Selected model-facing objects, grouped by scene.
    "objects": [
        [
            {
                # Original canonical object fields are preserved.
                "track_id": str,
                "agent_class": str,
                "target_agent": bool,
                "use_as_past": bool,
                "use_as_context": bool,
                "past_traj": list[list[float]],
                "current_state": dict,
                "future_traj": list[list[float]],
                "metadata": dict,

                # Fields added by SceneLoader.
                "sample_index": int, # Scene position inside this batch.
                "sample_id": str,
                "scenario_id": str | None,
                "scene_id": str | int | None,
            },
            # ...selected objects from this scene
        ],
        # ...one object list per scene
    ],

    # Original object positions for each selected object.
    "selected_indices": list[list[int]],

    # Counts before and after agent selection.
    "num_objects": list[int], # Complete object count per scene.
    "num_agents": list[int],  # Selected object count per scene.

    # Scene-aligned identifiers and optional context.
    "sample_ids": list[str],
    "scenario_ids": list[str | None],
    "scene_ids": list[str | int | None],
    "ego_states": list[dict | None],
    "sensors_data": list[dict | None],
    "map_data": list[dict | None],
    "metadata": list[dict | None],

    # Object-aligned values, nested by scene.
    "track_ids": list[list[str | None]],
    "class_names": list[list[str]],
    "target_agent": list[list[bool]],
    "use_as_context": list[list[bool]],
    "use_as_past": list[list[bool]],
}
```

Every nested identifier or role list is aligned one-to-one with `objects`.
Every scene-level list is aligned one-to-one with `samples`.

## Registry compatibility

The loader is registered as `scene`. It supports the `displacement` and
`relative_position` trajectory preprocessors and every registered map
preprocessor that consumes the canonical vector-map contract.

Example configuration:

```bash
python train.py \
  --dataloader scene \
  --batch_size 32 \
  --num_workers 4 \
  --dataloader.include_context_agents true \
  --dataloader.load_sensors false \
  ...
```
