# TrackLoader

`TrackLoader` converts canonical scene-window samples into batches of
independent agent tracks. It is intended for trajectory-only models that do
not consume surrounding agents, maps, sensors, or ego state.

The source dataset still returns the standard scene-window format described in
the [data integration contract](../datasets/data_contract.md). The loader
changes only how eligible objects are selected and batched.

## Logic

For every source scene, the loader:

1. Loads the scene once.
2. Selects every object whose `use_as_past` flag is `true`.
3. Adds the selected objects to a track buffer.
4. Emits a batch whenever the buffer contains `batch_size` tracks.
5. Emits the final smaller batch after the last scene.

`target_agent` is not a selection condition. A non-target object with a clean
trajectory may therefore be used as an independent training track when
`use_as_past=true`. The object's original role flags remain available in the
returned object dictionary.

For example, suppose three scenes contain 20, 10, and 5 eligible tracks and
`batch_size=32`:

```text
scene A: 20 tracks ─┐
scene B: 10 tracks ─┼─ buffer: 30 tracks
scene C:  5 tracks ─┘
                     ├─ batch 1: 32 tracks
                     └─ batch 2:  3 tracks
```

Each scene is loaded only once during that epoch. Tracks from different scenes
may appear in the same batch because a track-layout model treats them as
independent examples.

When `shuffle=true`, both the source-scene order and the eligible-track order
inside each scene are shuffled. When `shuffle=false`, their original order is
preserved.

Map data, sensor data, ego state, surrounding-agent context, and complete scene
samples are intentionally not copied into a track batch. Use `SceneLoader`
when a model requires any of that information.

## Parameters

Defaults are defined in `core/training/registry/specs/dataloaders/track.yaml`.

| Parameter | Default | Description |
| --- | ---: | --- |
| `dataset` | Injected | Dataset that returns canonical scene-window dictionaries. It is supplied by the training or inference pipeline rather than YAML. |
| `batch_size` | `32` | Maximum number of independent tracks in one returned batch. The last batch may be smaller. |
| `shuffle` | `false` | Shuffle source scenes and the eligible objects within every scene. |
| `num_workers` | `4` | Number of worker processes used by the internal PyTorch loader to load scenes. `0` loads them in the main process. |

`batch_size` must be positive, and `num_workers` must be non-negative.

## Functions

| Function | Inputs | Output |
| --- | --- | --- |
| `_return_scene()` | One canonical scene sample loaded by a worker. | The same sample unchanged. It disables PyTorch's automatic batching and collation. |
| `__init__()` | `dataset`, `batch_size`, `shuffle`, and `num_workers`. | Initializes the loader and its internal one-scene-at-a-time PyTorch loader. |
| `_validate_parameters()` | No arguments; validates stored configuration. | No value. Raises `ValueError` for an invalid batch size or worker count. |
| `__iter__()` | No arguments. | Yields track-layout batches containing at most `batch_size` objects. |
| `__len__()` | No arguments. | Returns the exact number of batches after one complete epoch has established it. Before then, raises `TypeError`. |
| `_build_batch()` | Ordered `(scene_sample, object)` pairs from the buffer. | One track-layout batch dictionary. |

The batch count is deliberately unknown before the first complete iteration.
Computing it earlier would require eagerly loading and scanning every scene,
which would defeat the loader's streaming behavior. Training and evaluation
therefore use an indeterminate progress total during the first epoch. Once the
epoch finishes, `len(loader)` returns the cached batch count.

## Returned batch format

The loader returns a Python dictionary. It does not pad trajectories or convert
them into model tensors; the selected model's trajectory preprocessor performs
that work afterward.

```python
{
    "layout": "track", # Identifies independent-track batching.

    "objects": [
        {
            # Original canonical object fields are preserved, including:
            "track_id": str,
            "agent_class": str,
            "target_agent": bool,
            "use_as_past": bool,    # Always true for selected objects.
            "use_as_context": bool,
            "past_traj": list[list[float]],
            "current_state": dict,
            "future_traj": list[list[float]],
            "metadata": dict,

            # Fields added by TrackLoader:
            "sample_index": int,    # Position inside this returned batch.
            "sample_id": str,       # Source scene-window sample ID.
            "scenario_id": str | None,
            "scene_id": str | int | None,
        },
        # ...up to batch_size objects
    ],

    # The following lists are aligned one-to-one with objects.
    "sample_ids": list[str],
    "scenario_ids": list[str | None],
    "scene_ids": list[str | int | None],
    "track_ids": list[str | None],
    "class_names": list[str],
}
```

If a source sample has no `sample_id`, the loader uses its `scenario_id`; if
neither exists, it creates a local fallback identifier. A missing agent class
is reported as `"unknown"` in `class_names`.

## Registry compatibility

The track loader is registered as `track` and currently supports the
`displacement` and `relative_position` trajectory preprocessors. Models that
need scene interaction, map context, ego motion, or sensor inputs must use a
scene-layout dataloader instead.

Example selection from the command line:

```bash
python train.py \
  --dataloader track \
  --batch_size 512 \
  --num_workers 4 \
  ...
```
