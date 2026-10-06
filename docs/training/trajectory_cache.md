# Training trajectory cache

Trajectory caching is enabled by default for `displacement`,
`relative_position`, and `heading_relative_position`:

```bash
--preprocessor displacement --trajectory_preprocessor.cache_features true
```

Set `cache_features false` to keep the original loading and preprocessing path.
`trajectory_preprocessor` is a parameter-namespace alias for `preprocessor`;
the existing `--preprocessor` selector and checkpoint component names are
unchanged. Conflicting alias/canonical cache settings are rejected.

## Lifetime

`TrainingPipeline.fit()` creates a private directory beneath
`cache/trajectory_features/training_runs/run-<unique-id>/`. Training and
validation use separate indexed SQLite files. A scene's first visit loads the
source and computes trajectory preprocessing; later visits replay the cached
scene and features. Complete scene rows are written transactionally. Multiple
workers have separate connections, and no full-split RAM cache is created.

The run manager closes active loader workers/connections and removes its own
directory on normal completion, Python exceptions, or Ctrl+C. Concurrent runs
have separate directories. SIGKILL, power loss, or cleanup I/O failures can
leave orphan directories. There is no cross-run reuse or user-selected cache
path. Standalone evaluation and public model inference do not activate caches,
even if a checkpoint's preprocessor configuration contains `cache_features`.

## Cache boundary

The cache retains complete canonical scene/object fields and all object order,
IDs, categories, target/context flags, history, current state, future state,
ego and map data. Sensor references are retained, not decoded sensor arrays.
Usable-history and context objects additionally carry the complete result of
the deterministic trajectory preprocessor, including masks, anchors and an
explicit `None` for an unusable trajectory.

Cached features use NumPy arrays in worker transport to avoid one PyTorch
shared-memory handle per small tensor. The shared model helper validates the
representation/length signature and creates isolated CPU tensors. It does not
cache learned encoder outputs, device tensors, batch padding, or predictions.
Canonical map/interaction inputs remain available to their existing paths;
their feature computation and map-cache lifecycle are unchanged.

With `dataset.common_coordinates=true`, dataset coordinates are normalized
before caching. The scene namespace includes the source coordinate profile and
transform version, separating these entries from default-coordinate entries.
Default namespaces remain unchanged. Checkpoints also save the resolved
coordinate and temporal input contract independently of the private cache.

Prepared dataset views select source groups before cache wrappers are
constructed. Scene namespaces include the dataset view ID, so different
memberships or extraction settings do not share map-feature namespaces. See
[sampling preparation](../../sampling/README.md) for creation and
manifest-reuse options.

Shuffling and batching happen after cache lookup. Cluster-balanced training
undersampling is no longer supported. Only the source population configured
for that run is visited/cached; ordinary dataset fractions and temporal
sampling settings are unchanged.

## Expected benefit and limits

The cache removes repeated source scene reads/construction and trajectory
preprocessing for previously visited windows. A 4,000-track batch may combine
many indexed scene reads; it is not promised to be one disk read. The first
visit also pays serialization and writing costs. Speedup depends on the native
reader, disk, number of workers and amount of context stored.

Initial dataset construction still happens once per run. Native readers may
retain their own scenario/window indices or eagerly loaded data in RAM; this
cache does not remove those allocations. Overlapping scene windows and map
payloads can expand disk usage. Measure a small portion before a full run and
ensure sufficient local disk space. Cache files are private trusted run
artifacts, not a supported format for loading external serialized data.
