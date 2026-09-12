# Hierarchical motion clustering

`cluster.py` reuses the registered dataset and track/scene loader, always on the
**train** split with complete observation and future windows. Clustering only
groups trajectories: it does not balance groups, drop examples, or calculate
sampling weights.

The hierarchy is **category → curvature group → speed subgroup**:

1. Within each category, fit MiniBatchKMeans using a centered cumulative
   embedding of the ten-bin curvature histograms. Speed cannot influence this
   first assignment.
2. Compute the four speed statistics' median/IQR normalization once per category.
3. Within each curvature group, fit MiniBatchKMeans using only those normalized
   speed statistics. Curvature and speed never share a combined distance.

`--curvature_k` (default 10) and `--speed_k` (default 3) are **maximum** group
counts, not a requirement to invent groups. Each fit is limited to the number
of distinct feature vectors; only occupied centers are retained. The CLI reports
requested maxima, effective fit counts, occupied counts, and populations.
Constant and tiny groups remain represented, and every input window receives
exactly one parent and child. The former `--num_clusters` fitting option is
removed.

Feature extraction remains unchanged (motion feature schema version 2). The four
speed statistics are median speed, terminal speed, speed trend, and speed IQR.
The ten curvature histogram bins are undefined, four negative-bend bands,
near-straight, and four positive-bend bands. Near-straight means magnitude
<= 0.002 rad/m; bending magnitudes are split at 0.01, 0.02, and 0.10 rad/m.
Magnitude upper edges are inclusive for both signs. Features cover
past + current + future and contain no absolute
trajectory position; neither speed statistics nor curvature buckets are added.

### Curvature distance

The curvature metric uses the order of the nine defined bins, from strongest
negative bending through straight to strongest positive bending. For histogram
`[u, p1, ..., p9]`, let `m = sum(p1, ..., p9)` and
`Fi = p1 + ... + pi`. Fitting and assignment use Euclidean distance on:

```text
[u, F1 - m/2, F2 - m/2, ..., F8 - m/2]
```

The undefined fraction `u` is separate; it is not placed at one end of the
signed-curvature scale. Centering the cumulative coordinates makes the metric
symmetric when left and right bins are reversed. Pure adjacent defined bins
have squared distance 1, while the two defined extremes have squared distance
8. Pure undefined has squared distance 3 from any pure defined bin.

This is an equally spaced **bin-rank** distance, not an exact curvature-value or
Wasserstein distance. It changes only the curvature clustering metric:
MiniBatchKMeans, histogram extraction, speed normalization and speed clustering
remain unchanged. No metric switch or combined speed/curvature weight is added.

```bash
/home/nadya/anaconda3/bin/python cluster.py \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --dataloader track \
  --obs_len 1s \
  --pred_len 2s \
  --batch_size 512 \
  --num_workers 0 \
  --curvature_k 10 \
  --speed_k 3 \
  --cluster_seed 42 \
  --cluster_dir clustering/clustered/opv2v_motion_cumulative_c10_s3_obs1s_pred2s \
  --visualize \
  --num_representatives 10 \
  --output_dir outputs/clustering/opv2v_motion_cumulative_c10_s3_obs1s_pred2s
```

This is CPU-only; no training or GPU model is involved. The fitted artifact is
`clustering/clustered/opv2v_motion_cumulative_c10_s3_obs1s_pred2s/motion_clusters.json`.
Without `--cluster_dir`, the destination is
`clustering/clustered/<dataset>_motion_c<C>_s<S>`. The new artifact format is
version 3 (distinct from unchanged feature schema version 2). It explicitly
records `curvature_metric="centered_cumulative_euclidean"`, nine-dimensional
curvature metric centers
and populations, child speed centers and populations, fitted normalization,
requested/effective counts, exact feature schema and horizons/FPS, fit settings,
source configuration, and a content identity. It does **not** save per-trajectory
labels, raw trajectories, or a pickled estimator. Existing nonempty destination
folders are refused instead of overwritten; old artifacts are not migrated.
Existing version-2 hierarchical artifacts remain readable and use their saved
raw-histogram Euclidean metric for assignment. They are never silently
reinterpreted as cumulative-distance models.

`--visualize` writes PNGs under `--output_dir`:

- One overview per category with curvature-group counts and the original
  ten-bin centroid histograms, reconstructed from metric centers. Captions
  identify the fitting metric; cumulative coordinates are not shown as buckets.
- One detail image per curvature group with its speed subgroups, populations,
  and speed statistics. Each subgroup shows the nearest real exemplar plus up
  to `--num_representatives` additional nearest distinct windows (default 10).

There is no reconstructed "centroid trajectory": a histogram centroid describes
a distribution, not a path. Plots translate the first position to zero and
rotate the first reliable direction to +x, without mirroring or length scaling.
Past/future and the current position remain visible. Nearest examples are
diagnostic representatives, not a random audit of cluster quality. Plotting and
representative retrieval reuse the existing pipeline.

Features and identifiers are collected in memory for fitting. Only selected XY
examples are retrieved, via a second pass through the same loader. The CLI
always clusters: `--cluster`, `--shard_size`, and feature-shard export have been
removed. No extraction shards or new dataset format are required.

## Code layout

- `cluster.py`: CLI; reuses the registered datasets/loaders and shared config utilities.
- `clustering.py`: hierarchical fitting, fitted JSON save/load, and assignment.
- `pipeline.py`: loader iteration, feature collection, and representative plots.
- `features/motion.py`: full-trajectory speed and curvature features.
- `features/map.py`, `features/interaction.py`: retained placeholders.
- `clustered/`: fitted clusterers; existing files are preserved.

Feature and artifact contracts are checked at their boundaries. Internal plot
helpers trust the validated pipeline results instead of repeating those checks.

For canonical trajectory objects, `assign_trajectory_clusters(clusterer, objects)`
combines existing extraction and assignment, returning ordered
`(sample_id, track_id, category, curvature_id, speed_id)` tuples for hierarchical
artifacts. For already extracted features, `assign_motion_clusters(...)` remains
available. Load fitted state with
`load_motion_clusterer(..., expected_feature_schema=motion_feature_schema(...))`.
Assignment reuses saved normalization and never refits. Unknown categories or
incompatible feature definitions/horizons raise errors.

## Training-track undersampling

For a fitted hierarchical artifact (version 2 or 3), add these options to a
full-window `train.py --dataloader track` command:

```bash
--sampling_path clustering/clustered/opv2v_motion_cumulative_c10_s3_obs1s_pred2s/motion_clusters.json \
--sampling_seed 42
```

`--sampling_seed` is optional (default 42). No manual cap is needed: the hierarchy
uses a **mean curvature cap, then capped-equal speed allocation**. It does not
balance categories against one another.

`training/sampling.py` assigns supervised full-window targets in one CPU pass
through the existing TrackLoader, keeping stable IDs grouped by
`(category, curvature_id, speed_id)` in memory. All populations and budgets come
from these actual training targets, not the saved artifact's fitting counts.
Non-target context agents do not consume budgets; assignments reuse the saved
clusterer without refitting.

Within each category:

1. Compute the integer mean of its nonempty curvature-group populations,
   rounded down. Empty parents do not enter the mean. Compute this cap once;
   do not recompute it after trimming.
2. Keep every trajectory in parents at or below the cap, preserving their speed
   proportions. Give larger parents a budget equal to the cap.
3. In each reduced parent, divide its budget as equally as possible across
   available speed subgroups. Keep small children complete, and redistribute
   their unused allocation among larger children. Integer remainder ties use
   stable speed IDs.

For the current OPV2V population, the cap is `floor(101453 / 10) = 10145`:

| Curvature group | Available speed-subgroup counts | Retained counts per epoch |
|---|---|---|
| C1: mostly straight | `[24020, 10795, 3747]` | `[3382, 3382, 3381]` |
| C3: mostly undefined curvature | `[17884, 837, 500]` | `[8808, 837, 500]` |
| Other eight parents | 43,670 total | All 43,670 |
| **Total** | **101,453** | **63,960** |

Those numbers are an example, not hard-coded budgets. Training prints the actual
before/after parent and child counts before the first epoch.

Before each epoch, the trainer supplies its explicit epoch number. Children with
reduced allocations receive a fresh without-replacement draw from an
epoch-seeded private RNG; untouched children stay complete. Sorting stable IDs
makes membership independent of scene order, batch size, and worker count.
Draws may overlap across epochs, but never repeat the same
`(sample_id, track_id)` within one epoch.

### Existing flat artifacts

Flat version-1 artifacts with the current feature schema remain readable and
assignable, with the existing per-cluster cap policy. Their assignment API still
returns `(sample_id, track_id, category, cluster_id)`; there is no flat fitting
mode. For a fitted flat artifact, specify a positive manual cap:

```bash
--sampling_path clustering/clustered/opv2v_motion_k20_obs1s_pred2s/motion_clusters.json \
--max_tracks_per_cluster 5000 \
--sampling_seed 42
```

Each flat `(category, cluster_id)` retains `min(group_count, cap)` windows per
epoch. Flat artifacts without a manual cap, and hierarchical artifacts with a
manual cap, are rejected before assigning training trajectories; the sampler
never guesses a different policy.

### Shared loader behaviour

Without `--sampling_path`, training is unchanged. Sampling supports the gradient
and adversarial trainers, not scene loaders or offline fitting. Partial
observation/future windows are rejected; the saved clusterer's feature schema,
horizons, and FPS must match the training data. Artifacts with incompatible
feature schemas (such as the earlier six-bin version) must be refitted.

TrackLoader filters before its existing batch buffer, so selected tracks are
repacked into ordinary batches. All source scenes are still read each epoch;
this reduces model work, not necessarily dataset I/O. No trajectories are
deleted, duplicated, augmented, or generated.

The checkpoint's sampling metadata records the artifact identity, policy,
budgets, seed, and before/after counts. It contains no trajectory IDs or processed dataset.
No disk label cache is created; assignments are recomputed for each training
run. Validation/evaluation are unsampled, and inference does not load or require
the clustering file. Scene balancing and map/interaction features remain future
work.
